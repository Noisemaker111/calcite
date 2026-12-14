use super::block_states::BLOCK_STATE;
use super::checked::Checked;
use super::climate::CLIMATE_PARAMETER;
use super::density_function::DENSITY_FUNCTION;
use super::materials::MATERIAL_RULE;
use super::positions::{DIMENSION_MAX_Y, DIMENSION_MIN_Y};
use crate::schema::{Field, INT, Preset, Schema, codec_int_range, defaulted, fixed_reference, list, optional, required};
use crate::value::Value;

const Y_SIZE: i32 = 4064;
const NOISE_FIELDS: [Field; 4] = [
    required("min_y", &codec_int_range(DIMENSION_MIN_Y, DIMENSION_MAX_Y)),
    required("height", &codec_int_range(0, Y_SIZE)),
    // 1.21.1's cell-size fields (dropped by 26.4); kept so older jars load and their
    // interpolation cell size is available to the worldgen tables.
    optional("size_horizontal", &codec_int_range(1, 64)),
    optional("size_vertical", &codec_int_range(1, 64)),
];
const NOISE: Schema = Schema::Custom(&Checked { fields: &NOISE_FIELDS, check: guard_y });
static ROUTER: Schema = Schema::Record(&[
    required("temperature", &DENSITY_FUNCTION),
    required("vegetation", &DENSITY_FUNCTION),
    required("continents", &DENSITY_FUNCTION),
    required("erosion", &DENSITY_FUNCTION),
    required("depth", &DENSITY_FUNCTION),
    required("ridges", &DENSITY_FUNCTION),
    required("chunk_surface_level", &DENSITY_FUNCTION),
    required("final_density", &DENSITY_FUNCTION),
]);
static AQUIFERS: Schema = Schema::Record(&[
    required("barrier", &DENSITY_FUNCTION),
    required("fluid_level_floodedness", &DENSITY_FUNCTION),
    required("fluid_level_spread", &DENSITY_FUNCTION),
    required("lava", &DENSITY_FUNCTION),
    required("exclusion", &DENSITY_FUNCTION),
    required("surface_level", &DENSITY_FUNCTION),
]);
static SPAWN_TARGET: Schema = Schema::Map(&fixed_reference("minecraft:worldgen/density_function"), &CLIMATE_PARAMETER);
static DEBUG_ENTRY: Schema = Schema::Record(&[required("label", &Schema::String), required("function", &DENSITY_FUNCTION)]);

pub const MIN_Y: usize = 0;
pub const HEIGHT: usize = 1;

pub static NOISE_SETTINGS: Schema = Schema::Record(&[
    required("noise", &NOISE),
    required("default_fluid", &BLOCK_STATE),
    required("noise_router", &ROUTER),
    required("material_rule", &MATERIAL_RULE),
    required("spawn_target", &list(&SPAWN_TARGET)),
    required("sea_level", &INT),
    required("disable_mob_generation", &Schema::Bool),
    optional("aquifers", &AQUIFERS),
    required("legacy_random_source", &Schema::Bool),
    defaulted("debug_functions", &list(&DEBUG_ENTRY), Preset::EmptyList),
]);

fn guard_y(value: &Value) -> Option<String> {
    let (min_y, height) = (value.at(MIN_Y).int(), value.at(HEIGHT).int());
    if min_y + height > DIMENSION_MAX_Y + 1 {
        return Some(format!("min_y + height cannot be higher than: {}", DIMENSION_MAX_Y + 1));
    }
    if height % 16 != 0 {
        return Some("height has to be a multiple of 16".to_owned());
    }
    (min_y % 16 != 0).then(|| "min_y has to be a multiple of 16".to_owned())
}
