use super::block_states::BLOCK_STATE;
use super::density_function::DENSITY_FUNCTION;
use super::positions::VERTICAL_ANCHOR;
use crate::schema::{DOUBLE, Dispatch, INT, Kinds, Preset, Schema, case, codec_float_range, codec_int_range, defaulted, holder, list, required};

pub const MATERIAL_RULE_REGISTRY: &str = "minecraft:worldgen/material_rule";
pub const MATERIAL_CONDITION_REGISTRY: &str = "minecraft:worldgen/material_condition";

pub static MATERIAL_RULE: Schema = holder(MATERIAL_RULE_REGISTRY, &MATERIAL_RULE_DIRECT);
pub static MATERIAL_CONDITION: Schema = holder(MATERIAL_CONDITION_REGISTRY, &MATERIAL_CONDITION_DIRECT);

const DEPTH_MULTIPLIER: Schema = codec_int_range(-20, 20);
const CAVE_SURFACE: Schema = Schema::Enum(&["ceiling", "floor"]);
static RULES: Schema = list(&MATERIAL_RULE);

pub static MATERIAL_RULE_DIRECT: Schema = Schema::Dispatch(Dispatch {
    key: "type",
    kinds: Kinds::Registry("minecraft:worldgen/material_rule_type"),
    cases: &[
        case("minecraft:block", &Schema::Record(&[required("result_state", &BLOCK_STATE)])),
        case("minecraft:bandlands", &Schema::Unit),
        case("minecraft:sequence", &Schema::Record(&[required("sequence", &RULES)])),
        case("minecraft:condition", &Schema::Record(&[required("if_true", &MATERIAL_CONDITION), required("then_run", &MATERIAL_RULE)])),
        case(
            "minecraft:ore_vein",
            &Schema::Record(&[
                required("ore_block", &BLOCK_STATE),
                required("raw_ore_block", &BLOCK_STATE),
                required("filler_block", &BLOCK_STATE),
                required("raw_ore_chance", &codec_float_range(0.0, 1.0)),
                required("density", &DENSITY_FUNCTION),
                required("richness", &DENSITY_FUNCTION),
                required("filler_gap", &DENSITY_FUNCTION),
            ]),
        ),
        // 1.21.1's OreVeinifier as a material rule (26.4 applies veins through the
        // ore_vein case above with different semantics); accepted so older jars load.
        case(
            "minecraft:ore_vein_legacy",
            &Schema::Record(&[
                required("toggle", &DENSITY_FUNCTION),
                required("ridged", &DENSITY_FUNCTION),
                required("gap", &DENSITY_FUNCTION),
            ]),
        ),
    ],
});

pub static MATERIAL_CONDITION_DIRECT: Schema = Schema::Dispatch(Dispatch {
    key: "type",
    kinds: Kinds::Registry("minecraft:worldgen/material_condition_type"),
    cases: &[
        case("minecraft:biome", &Schema::Record(&[required("biome_is", &Schema::HolderSet("minecraft:worldgen/biome"))])),
        case(
            "minecraft:noise_threshold",
            &Schema::Record(&[
                required("noise", &Schema::Identifier),
                required("min_threshold", &DOUBLE),
                required("max_threshold", &DOUBLE),
                defaulted("is_3d", &Schema::Bool, Preset::Bool(false)),
            ]),
        ),
        case(
            "minecraft:vertical_gradient",
            &Schema::Record(&[
                required("random_name", &Schema::Identifier),
                required("true_at_and_below", &VERTICAL_ANCHOR),
                required("false_at_and_above", &VERTICAL_ANCHOR),
            ]),
        ),
        case(
            "minecraft:y_above",
            &Schema::Record(&[required("anchor", &VERTICAL_ANCHOR), required("surface_depth_multiplier", &DEPTH_MULTIPLIER), required("add_stone_depth", &Schema::Bool)]),
        ),
        case(
            "minecraft:water",
            &Schema::Record(&[required("offset", &INT), required("surface_depth_multiplier", &DEPTH_MULTIPLIER), required("add_stone_depth", &Schema::Bool)]),
        ),
        case("minecraft:temperature", &Schema::Unit),
        case("minecraft:steep", &Schema::Unit),
        case("minecraft:not", &Schema::Record(&[required("invert", &MATERIAL_CONDITION)])),
        case("minecraft:hole", &Schema::Unit),
        case("minecraft:above_preliminary_surface", &Schema::Unit),
        case(
            "minecraft:stone_depth",
            &Schema::Record(&[
                required("offset", &INT),
                required("add_surface_depth", &Schema::Bool),
                required("secondary_depth_range", &INT),
                required("surface_type", &CAVE_SURFACE),
            ]),
        ),
    ],
});
