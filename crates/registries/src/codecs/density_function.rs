use calcite_java::float_to_string;

use super::checked::Checked;
use super::noise::NOISE;
use super::positions::{DIMENSION_MAX_Y, DIMENSION_MIN_Y, VEC3I, VERTICAL_ANCHOR};
use crate::schema::{
    DOUBLE, Dispatch, FLOAT, Field, INT, Kinds, ListShape, POSITIVE_INT, Preset, Schema, case, codec_double_range, codec_float_range, codec_int_range, defaulted, holder, list,
    non_empty_list, required,
};
use crate::value::Value;

pub const DENSITY_FUNCTION_REGISTRY: &str = "minecraft:worldgen/density_function";
pub const NOISE_VALUE: Schema = codec_float_range(-1_000_000.0, 1_000_000.0);
pub const AXIS: Schema = Schema::Enum(&["x", "y", "z"]);
pub const METRICS: [&str; 4] = ["euclidean", "euclidean_squared", "manhattan", "chebyshev"];
pub const TILINGS: [&str; 3] = ["clamp_to_edge", "repeat", "mirrored_repeat"];
pub const UPSCALE_MODES: [&str; 5] = ["nearest_neighbor", "interpolate_linear", "interpolate_cosine", "interpolate_cubic", "b_spline_cubic"];

pub static DENSITY_FUNCTION: Schema = holder(DENSITY_FUNCTION_REGISTRY, &DENSITY_FUNCTION_DIRECT);
pub static DENSITY_FUNCTION_DIRECT: Schema = Schema::Either(&NOISE_VALUE, &TYPED);

const ZERO: Preset = Preset::Built(|| constant(0.0));
const ONE: Preset = Preset::Built(|| constant(1.0));

pub fn constant(value: f32) -> Value {
    Value::Inline(Box::new(Value::First(Box::new(Value::Float(value)))))
}

const fn function(name: &'static str) -> Field {
    required(name, &DENSITY_FUNCTION)
}

const SCALE: Schema = codec_double_range(0.001, 1000.0);
const SMEAR: Schema = codec_double_range(1.0, 8.0);
static FUNCTIONS: Schema = Schema::List(ListShape { element: &DENSITY_FUNCTION, min: 2, max: i32::MAX as usize });
const LOWER_BOUND: Schema = codec_int_range(DIMENSION_MIN_Y * 2, DIMENSION_MAX_Y * 2);
static INPUT: Schema = Schema::Record(&[function("input")]);
static ROUNDED: Schema = Schema::Record(&[function("input"), defaulted("multiple", &DENSITY_FUNCTION, ONE)]);
static PAIR: Schema = Schema::Record(&[function("left"), function("right")]);
static NOISE_INPUT: Schema = Schema::Record(&[required("noise", &NOISE)]);
static SPLINE_POINT: Schema = Schema::Record(&[required("location", &FLOAT), required("value", &SPLINE), required("derivative", &FLOAT)]);
static SPLINE_POINTS: Schema = non_empty_list(&SPLINE_POINT);
static MULTIPOINT: Schema = Schema::Record(&[function("coordinate"), required("points", &SPLINE_POINTS)]);
pub static SPLINE: Schema = Schema::Either(&FLOAT, &MULTIPOINT);

static GRADIENT_COORDINATE: Schema = Schema::Either(&INT, &VERTICAL_ANCHOR);
static GRADIENT_FIELDS: [Field; 6] = [
    required("axis", &AXIS),
    defaulted("tiling", &Schema::Enum(&TILINGS), Preset::Str("clamp_to_edge")),
    required("from_coordinate", &GRADIENT_COORDINATE),
    required("to_coordinate", &GRADIENT_COORDINATE),
    required("from_value", &NOISE_VALUE),
    required("to_value", &NOISE_VALUE),
];
static CLAMP_FIELDS: [Field; 3] = [function("input"), required("min", &NOISE_VALUE), required("max", &NOISE_VALUE)];
static INTERVAL_FIELDS: [Field; 3] = [function("input"), required("thresholds", &list(&NOISE_VALUE)), required("functions", &FUNCTIONS)];
static UPSCALE_AXIS: Schema = Schema::Record(&[required("mode", &Schema::Enum(&UPSCALE_MODES)), required("cell_size", &codec_int_range(1, 64))]);
static DOMAIN_WARP_FIELDS: [Field; 4] = [
    function("input"),
    defaulted("offset_x", &DENSITY_FUNCTION, ZERO),
    defaulted("offset_y", &DENSITY_FUNCTION, ZERO),
    defaulted("offset_z", &DENSITY_FUNCTION, ZERO),
];

fn gradient(value: &Value) -> Option<String> {
    let (from, to) = (value.at(2), value.at(3));
    if from == to {
        return Some("from_coordinate cannot be equal to to_coordinate".to_owned());
    }
    let axis = value.at(0).text();
    let absolute = |coordinate: &Value| matches!(coordinate, Value::First(_));
    (axis != "y" && !(absolute(from) && absolute(to))).then(|| format!("Cannot use vertical anchor for {axis} axis"))
}

fn is_zero(function: &Value) -> bool {
    let Value::Inline(direct) = function else {
        return false;
    };
    let value = match &**direct {
        Value::First(value) => value.float(),
        Value::Second(typed) => match typed.case() {
            (0, body) => body.at(0).float(),
            _ => return false,
        },
        _ => return false,
    };
    value.to_bits() == 0
}

fn domain_warp(value: &Value) -> Option<String> {
    (1..4)
        .all(|field| is_zero(value.at(field)))
        .then(|| "At least one of offset_x, offset_y, or offset_z must be specified".to_owned())
}

fn clamp(value: &Value) -> Option<String> {
    let (min, max) = (value.at(1).float(), value.at(2).float());
    (max < min).then(|| format!("min ({}) must be less than or equal to max ({})", float_to_string(min), float_to_string(max)))
}

fn interval(value: &Value) -> Option<String> {
    let thresholds: Vec<f32> = value.at(1).items().iter().map(Value::float).collect();
    let functions = value.at(2).items().len();
    if thresholds.len() != functions - 1 {
        return Some(format!("Expected {} thresholds for {functions} functions, but got {}", functions - 1, thresholds.len()));
    }
    let ordered = thresholds.windows(2).all(|pair| pair[0].total_cmp(&pair[1]).is_le());
    (!ordered).then(|| "Threshold values must be ordered from smallest to largest".to_owned())
}

static TYPED: Schema = Schema::Dispatch(Dispatch {
    key: "type",
    kinds: Kinds::Registry("minecraft:worldgen/density_function_type"),
    cases: &[
        case("minecraft:constant", &Schema::Record(&[required("value", &NOISE_VALUE)])),
        case("minecraft:blend_alpha", &Schema::Unit),
        case("minecraft:blend_offset", &Schema::Unit),
        case("minecraft:beardifier", &Schema::Unit),
        case(
            "minecraft:noise",
            &Schema::Record(&[
                required("noise", &NOISE),
                required("xz_scale", &DOUBLE),
                required("y_scale", &DOUBLE),
                defaulted("shift_x", &DENSITY_FUNCTION, ZERO),
                defaulted("shift_y", &DENSITY_FUNCTION, ZERO),
                defaulted("shift_z", &DENSITY_FUNCTION, ZERO),
            ]),
        ),
        case("minecraft:end_outer_islands", &Schema::Unit),
        case("minecraft:distance_to_point", &Schema::Record(&[required("point", &VEC3I), required("metric", &Schema::Enum(&METRICS))])),
        case("minecraft:gradient", &Schema::Custom(&Checked { fields: &GRADIENT_FIELDS, check: gradient })),
        case("minecraft:shift_a", &NOISE_INPUT),
        case("minecraft:shift_b", &NOISE_INPUT),
        case("minecraft:shift", &NOISE_INPUT),
        case("minecraft:abs", &INPUT),
        case("minecraft:square", &INPUT),
        case("minecraft:cube", &INPUT),
        case("minecraft:sqrt", &INPUT),
        case("minecraft:half_negative", &INPUT),
        case("minecraft:quarter_negative", &INPUT),
        case("minecraft:reciprocal", &INPUT),
        case("minecraft:negate", &INPUT),
        case("minecraft:squeeze", &INPUT),
        case("minecraft:log", &INPUT),
        case("minecraft:sign", &INPUT),
        case("minecraft:floor", &ROUNDED),
        case("minecraft:round", &ROUNDED),
        case("minecraft:ceil", &ROUNDED),
        case("minecraft:truncate", &ROUNDED),
        case("minecraft:add", &PAIR),
        case("minecraft:sub", &PAIR),
        case("minecraft:mul", &PAIR),
        case("minecraft:div", &PAIR),
        case("minecraft:min", &PAIR),
        case("minecraft:max", &PAIR),
        case("minecraft:pow", &Schema::Record(&[function("base"), function("exponent")])),
        case("minecraft:spline", &Schema::Record(&[required("spline", &SPLINE)])),
        case("minecraft:lerp", &Schema::Record(&[function("alpha"), function("first"), function("second")])),
        case("minecraft:clamp", &Schema::Custom(&Checked { fields: &CLAMP_FIELDS, check: clamp })),
        case(
            "minecraft:range_choice",
            &Schema::Record(&[
                function("input"),
                required("min_inclusive", &NOISE_VALUE),
                required("max_exclusive", &NOISE_VALUE),
                function("when_in_range"),
                function("when_out_of_range"),
            ]),
        ),
        case("minecraft:interval_select", &Schema::Custom(&Checked { fields: &INTERVAL_FIELDS, check: interval })),
        case("minecraft:cache", &INPUT),
        case("minecraft:blend_density", &INPUT),
        case(
            "minecraft:upscale",
            &Schema::Record(&[function("input"), required("x", &UPSCALE_AXIS), required("y", &UPSCALE_AXIS), required("z", &UPSCALE_AXIS)]),
        ),
        case("minecraft:domain_warp", &Schema::Custom(&Checked { fields: &DOMAIN_WARP_FIELDS, check: domain_warp })),
        case("minecraft:slice", &Schema::Record(&[required("axis", &AXIS), required("coordinate", &INT), function("input")])),
        case(
            "minecraft:find_top_surface",
            &Schema::Record(&[function("density"), function("upper_bound"), required("lower_bound", &LOWER_BOUND), required("cell_height", &POSITIVE_INT)]),
        ),
        case(
            "minecraft:old_blended_noise",
            &Schema::Record(&[
                required("xz_scale", &SCALE),
                required("y_scale", &SCALE),
                required("xz_factor", &SCALE),
                required("y_factor", &SCALE),
                required("smear_scale_multiplier", &SMEAR),
            ]),
        ),
        // 1.21.1 density types removed/merged by 26.4; accepted so older jars' worldgen
        // data loads (the bench normalizes 1.21.1's "argument" field to "input" first).
        case("minecraft:interpolated", &INPUT),
        case("minecraft:cache_once", &INPUT),
        case("minecraft:cache_2d", &INPUT),
        case("minecraft:cache_all_in_cell", &INPUT),
        case("minecraft:flat_cache", &INPUT),
        case(
            "minecraft:shifted_noise",
            &Schema::Record(&[
                required("noise", &NOISE),
                required("xz_scale", &DOUBLE),
                required("y_scale", &DOUBLE),
                defaulted("shift_x", &DENSITY_FUNCTION, ZERO),
                defaulted("shift_y", &DENSITY_FUNCTION, ZERO),
                defaulted("shift_z", &DENSITY_FUNCTION, ZERO),
            ]),
        ),
        case("minecraft:end_islands", &Schema::Unit),
        // Removed by 26.4; 1.21.1 semantics in tables::density (rarity-scaled noise).
        case(
            "minecraft:weird_scaled_sampler",
            &Schema::Record(&[
                function("input"),
                required("noise", &NOISE),
                required("rarity_value_mapper", &Schema::Enum(&["type_1", "type_2"])),
            ]),
        ),
    ],
});
