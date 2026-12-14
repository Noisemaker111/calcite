use std::collections::HashMap;

use calcite_registries::LoadedRegistry;
use calcite_registries::codecs::density_function::DENSITY_FUNCTION_DIRECT;
use calcite_registries::value::Value;

use crate::definition::{
    Axis, Binary, Def, DefId, DensityFunctionDef, GradientCoordinate, Metric, NoiseDef, Rounding, SplineDef, SplinePoint, Tiling, Unary, UpscaleAxis, UpscaleMode,
};
use crate::tables::leak;
use crate::tables::materials::anchor;
use crate::tables::noises::noise_def;

pub struct Density<'r> {
    noise_ids: HashMap<&'r str, u16>,
    function_ids: HashMap<&'r str, u16>,
    pub noises: Vec<NoiseDef>,
    pub defs: Vec<Def>,
    interned: HashMap<String, DefId>,
}

impl<'r> Density<'r> {
    pub fn new(noises: &'r LoadedRegistry, functions: &'r LoadedRegistry) -> Density<'r> {
        let ids = |registry: &'r LoadedRegistry| registry.entries.iter().enumerate().map(|(index, entry)| (entry.id.as_str(), index as u16)).collect();
        Density {
            noise_ids: ids(noises),
            function_ids: ids(functions),
            noises: noises.entries.iter().map(|entry| noise_def(leak::text(&entry.id), &entry.value)).collect(),
            defs: Vec::new(),
            interned: HashMap::new(),
        }
    }

    pub fn registry(&mut self, functions: &LoadedRegistry) -> Vec<DensityFunctionDef> {
        functions.entries.iter().map(|entry| DensityFunctionDef { name: leak::text(&entry.id), def: self.direct(&entry.value) }).collect()
    }

    pub fn function(&mut self, value: &Value) -> DefId {
        match value {
            Value::Reference(id) => {
                let index = *self.function_ids.get(id.as_str()).unwrap_or_else(|| panic!("the density function {id} is bound"));
                self.intern(Def::Reference(index))
            }
            Value::Inline(direct) => self.direct(direct),
            other => panic!("a density function is a reference or inline, not {other:?}"),
        }
    }

    pub fn noise(&mut self, value: &Value) -> u16 {
        match value {
            Value::Reference(id) => *self.noise_ids.get(id.as_str()).unwrap_or_else(|| panic!("the noise {id} is bound")),
            Value::Inline(parameters) => {
                self.noises.push(noise_def("", parameters));
                (self.noises.len() - 1) as u16
            }
            other => panic!("a noise is a reference or inline, not {other:?}"),
        }
    }

    fn intern(&mut self, def: Def) -> DefId {
        let key = format!("{def:?}");
        if let Some(&id) = self.interned.get(&key) {
            return id;
        }
        let id = self.defs.len() as DefId;
        self.defs.push(def);
        self.interned.insert(key, id);
        id
    }

    fn direct(&mut self, value: &Value) -> DefId {
        let def = match value {
            Value::First(constant) => Def::Constant(constant.float()),
            Value::Second(typed) => {
                let (index, body) = typed.case();
                self.typed(DENSITY_FUNCTION_DIRECT.case_name(index), body)
            }
            other => panic!("a direct density function is a constant or typed, not {other:?}"),
        };
        self.intern(def)
    }

    fn typed(&mut self, kind: &str, body: &Value) -> Def {
        let kind = kind.strip_prefix("minecraft:").unwrap_or(kind);
        if let Some(unary) = unary(kind) {
            return Def::Unary(unary, self.function(body.at(0)));
        }
        if let Some(rounding) = rounding(kind) {
            return Def::Round { rounding, input: self.function(body.at(0)), multiple: self.function(body.at(1)) };
        }
        if let Some(binary) = binary(kind) {
            return Def::Binary(binary, self.function(body.at(0)), self.function(body.at(1)));
        }
        match kind {
            "constant" => Def::Constant(body.at(0).float()),
            "blend_alpha" => Def::BlendAlpha,
            "blend_offset" => Def::BlendOffset,
            "beardifier" => Def::Beardifier,
            "end_outer_islands" => Def::EndIslands,
            "end_islands" => Def::EndIslandsFull,
            // 1.21.1's shifted_noise is 26.4's noise-with-shifts under another name:
            // both sample the noise at (x*xz_scale + shift_x, y*y_scale + shift_y,
            // z*xz_scale + shift_z) — see DensityFunctions$ShiftedNoise in 1.21.1.
            "noise" | "shifted_noise" => Def::Noise {
                noise: self.noise(body.at(0)),
                xz_scale: body.at(1).double(),
                y_scale: body.at(2).double(),
                shift: [3, 4, 5].map(|field| self.function(body.at(field))),
            },
            "shift_a" => Def::ShiftA(self.noise(body.at(0))),
            "shift_b" => Def::ShiftB(self.noise(body.at(0))),
            "shift" => Def::Shift(self.noise(body.at(0))),
            "distance_to_point" => Def::DistanceToPoint { point: ints(body.at(0)), metric: metric(body.at(1)) },
            "pow" => Def::Pow { base: self.function(body.at(0)), exponent: self.function(body.at(1)) },
            "gradient" => {
                Def::Gradient {
                    axis: axis(body.at(0)),
                    tiling: tiling(body.at(1)),
                    from: gradient_coordinate(body.at(2)),
                    to: gradient_coordinate(body.at(3)),
                    from_value: body.at(4).float(),
                    to_value: body.at(5).float(),
                }
            }
            "clamp" => Def::Clamp { input: self.function(body.at(0)), min: body.at(1).float(), max: body.at(2).float() },
            "lerp" => Def::Lerp { alpha: self.function(body.at(0)), first: self.function(body.at(1)), second: self.function(body.at(2)) },
            "range_choice" => Def::RangeChoice {
                input: self.function(body.at(0)),
                min: body.at(1).float(),
                max: body.at(2).float(),
                in_range: self.function(body.at(3)),
                out_of_range: self.function(body.at(4)),
            },
            "interval_select" => Def::IntervalSelect {
                input: self.function(body.at(0)),
                thresholds: leak::slice(body.at(1).items().iter().map(Value::float).collect()),
                functions: leak::slice(body.at(2).items().iter().map(|function| self.function(function)).collect()),
            },
            "cache" => Def::Cache(self.function(body.at(0))),
            "cache_once" => Def::CacheOnce(self.function(body.at(0))),
            "cache_2d" => Def::Cache2d(self.function(body.at(0))),
            "cache_all_in_cell" => Def::CacheAllInCell(self.function(body.at(0))),
            "flat_cache" => Def::FlatCache(self.function(body.at(0))),
            "interpolated" => Def::Interpolated(self.function(body.at(0))),
            "weird_scaled_sampler" => Def::WeirdScaledSampler {
                input: self.function(body.at(0)),
                noise: self.noise(body.at(1)),
                mapper: if body.at(2).text() == "type_2" { 2 } else { 1 },
            },
            "blend_density" => Def::BlendDensity(self.function(body.at(0))),
            "upscale" => Def::Upscale { input: self.function(body.at(0)), axes: [1, 2, 3].map(|field| upscale_axis(body.at(field))) },
            "domain_warp" => Def::DomainWarp { input: self.function(body.at(0)), offsets: [1, 2, 3].map(|field| self.function(body.at(field))) },
            "slice" => Def::Slice { axis: axis(body.at(0)), coordinate: body.at(1).int(), input: self.function(body.at(2)) },
            "find_top_surface" => Def::FindTopSurface {
                density: self.function(body.at(0)),
                upper_bound: self.function(body.at(1)),
                lower_bound: body.at(2).int(),
                cell_height: body.at(3).int(),
            },
            "old_blended_noise" => Def::OldBlendedNoise {
                xz_scale: body.at(0).double(),
                y_scale: body.at(1).double(),
                xz_factor: body.at(2).double(),
                y_factor: body.at(3).double(),
                smear: body.at(4).double(),
            },
            _ => Def::Spline(self.spline(body.at(0))),
        }
    }

    fn spline(&mut self, value: &Value) -> SplineDef {
        match value {
            Value::First(constant) => SplineDef::Constant(constant.float()),
            Value::Second(multipoint) => SplineDef::Multipoint {
                coordinate: self.function(multipoint.at(0)),
                points: leak::slice(
                    multipoint
                        .at(1)
                        .items()
                        .iter()
                        .map(|point| SplinePoint { location: point.at(0).float(), value: self.spline(point.at(1)), derivative: point.at(2).float() })
                        .collect(),
                ),
            },
            other => panic!("a spline is a constant or a multipoint, not {other:?}"),
        }
    }
}

fn unary(kind: &str) -> Option<Unary> {
    Some(match kind {
        "abs" => Unary::Abs,
        "square" => Unary::Square,
        "cube" => Unary::Cube,
        "half_negative" => Unary::HalfNegative,
        "quarter_negative" => Unary::QuarterNegative,
        "negate" => Unary::Negate,
        "squeeze" => Unary::Squeeze,
        "sqrt" => Unary::Sqrt,
        "reciprocal" => Unary::Reciprocal,
        "log" => Unary::Log,
        "sign" => Unary::Sign,
        _ => return None,
    })
}

fn binary(kind: &str) -> Option<Binary> {
    Some(match kind {
        "add" => Binary::Add,
        "sub" => Binary::Sub,
        "mul" => Binary::Mul,
        "div" => Binary::Div,
        "min" => Binary::Min,
        "max" => Binary::Max,
        _ => return None,
    })
}

fn rounding(kind: &str) -> Option<Rounding> {
    Some(match kind {
        "floor" => Rounding::Floor,
        "round" => Rounding::Round,
        "ceil" => Rounding::Ceil,
        "truncate" => Rounding::Truncate,
        _ => return None,
    })
}

fn metric(value: &Value) -> Metric {
    match value.text() {
        "euclidean" => Metric::Euclidean,
        "euclidean_squared" => Metric::EuclideanSquared,
        "manhattan" => Metric::Manhattan,
        _ => Metric::Chebyshev,
    }
}

fn tiling(value: &Value) -> Tiling {
    match value.text() {
        "clamp_to_edge" => Tiling::ClampToEdge,
        "repeat" => Tiling::Repeat,
        _ => Tiling::MirroredRepeat,
    }
}

fn gradient_coordinate(value: &Value) -> GradientCoordinate {
    match value {
        Value::First(coordinate) => GradientCoordinate::Absolute(coordinate.int()),
        Value::Second(anchor_value) => GradientCoordinate::Anchor(anchor(anchor_value)),
        other => panic!("{other:?} is not a gradient coordinate"),
    }
}

fn upscale_axis(value: &Value) -> UpscaleAxis {
    let mode = match value.at(0).text() {
        "nearest_neighbor" => UpscaleMode::NearestNeighbor,
        "interpolate_linear" => UpscaleMode::InterpolateLinear,
        "interpolate_cosine" => UpscaleMode::InterpolateCosine,
        "interpolate_cubic" => UpscaleMode::InterpolateCubic,
        _ => UpscaleMode::BSplineCubic,
    };
    UpscaleAxis { mode, cell_size: value.at(1).int() }
}

fn axis(value: &Value) -> Axis {
    match value.text() {
        "x" => Axis::X,
        "y" => Axis::Y,
        _ => Axis::Z,
    }
}

fn ints(value: &Value) -> [i32; 3] {
    let items = value.items();
    [items[0].int(), items[1].int(), items[2].int()]
}
