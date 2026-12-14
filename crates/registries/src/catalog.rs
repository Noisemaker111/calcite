use crate::codecs::biome::{BIOME, BIOME_NETWORK};
use crate::codecs::feature_domain::validate_biomes;
use crate::codecs::carvers::CARVER_DIRECT;
use crate::codecs::features::{FEATURE_DIRECT, PLACED_FEATURE_DIRECT};
use crate::codecs::pools::TEMPLATE_POOL_DIRECT;
use crate::codecs::presets::{FLAT_PRESET_DIRECT, LEVEL_STEM, PARAMETER_LIST_DIRECT, WORLD_PRESET_DIRECT};
use crate::codecs::processors::PROCESSOR_LIST_DIRECT;
use crate::codecs::structure_sets::STRUCTURE_SET_DIRECT;
use crate::codecs::structures::STRUCTURE_DIRECT;
use crate::codecs::block_sound_set::BLOCK_SOUND_SET;
use crate::codecs::block_transformer::BLOCK_TRANSFORMER;
use crate::codecs::dispense_behavior::DISPENSE_BEHAVIOR;
use crate::codecs::dialog::DIALOG_DIRECT;
use crate::codecs::enchantment::ENCHANTMENT;
use crate::codecs::enchantment_providers::ENCHANTMENT_PROVIDER;
use crate::codecs::state_providers::STATE_PROVIDER;
use crate::codecs::chat_type::CHAT_TYPE;
use crate::codecs::damage_type::DAMAGE_TYPE;
use crate::codecs::density_function::DENSITY_FUNCTION_DIRECT;
use crate::codecs::materials::{MATERIAL_CONDITION_DIRECT, MATERIAL_RULE_DIRECT};
use crate::codecs::noise::NOISE_PARAMETERS;
use crate::codecs::noise_settings::NOISE_SETTINGS;
use crate::codecs::dimension_type::{DIMENSION_TYPE, DIMENSION_TYPE_NETWORK};
use crate::codecs::game_tests::{TEST_ENVIRONMENT, TEST_INSTANCE};
use crate::codecs::sulfur_cube::SULFUR_CUBE_ARCHETYPE;
use crate::codecs::trades::{TRADE_SET, VILLAGER_TRADE};
use crate::codecs::trial_spawner::TRIAL_SPAWNER_CONFIG;
use crate::codecs::timeline::{TIMELINE, TIMELINE_NETWORK, validate_timelines};
use crate::codecs::variants::*;
use crate::codecs::simple::{BANNER_PATTERN, DECORATED_POT_PATTERN, INSTRUMENT, JUKEBOX_SONG, PAINTING_VARIANT, TRIM_MATERIAL, TRIM_PATTERN, WORLD_CLOCK};
use crate::load::{LoadError, LoadedRegistry, Validation};
use crate::schema::Schema;

#[derive(Clone, Copy)]
pub enum Validator {
    None,
    NonEmpty,
    Custom(fn(&LoadedRegistry, &Validation) -> Vec<LoadError>),
}

#[derive(Clone, Copy)]
pub struct RegistryData {
    pub name: &'static str,
    pub element: &'static Schema,
    pub network: Option<&'static Schema>,
    pub validator: Validator,
    pub synced: bool,
}

const fn ported(name: &'static str, element: &'static Schema) -> RegistryData {
    RegistryData { name, element, network: None, validator: Validator::None, synced: true }
}

const fn unsynced(name: &'static str, element: &'static Schema) -> RegistryData {
    RegistryData { name, element, network: None, validator: Validator::None, synced: false }
}

const fn variant(name: &'static str, element: &'static Schema, network: &'static Schema) -> RegistryData {
    RegistryData { name, element, network: Some(network), validator: Validator::NonEmpty, synced: true }
}

const fn sounds(name: &'static str, element: &'static Schema) -> RegistryData {
    RegistryData { name, element, network: None, validator: Validator::NonEmpty, synced: true }
}

pub static WORLD_REGISTRIES: [RegistryData; 54] = [
    RegistryData { name: "minecraft:worldgen/biome", element: &BIOME, network: Some(&BIOME_NETWORK), validator: Validator::Custom(validate_biomes), synced: true },
    ported("minecraft:chat_type", &CHAT_TYPE),
    ported("minecraft:trim_pattern", &TRIM_PATTERN),
    ported("minecraft:trim_material", &TRIM_MATERIAL),
    variant("minecraft:wolf_variant", &WOLF_VARIANT, &WOLF_VARIANT_NETWORK),
    sounds("minecraft:wolf_sound_variant", &WOLF_SOUND_VARIANT),
    variant("minecraft:pig_variant", &PIG_VARIANT, &PIG_VARIANT_NETWORK),
    sounds("minecraft:pig_sound_variant", &PIG_SOUND_VARIANT),
    variant("minecraft:frog_variant", &FROG_VARIANT, &FROG_VARIANT_NETWORK),
    variant("minecraft:cat_variant", &CAT_VARIANT, &CAT_VARIANT_NETWORK),
    sounds("minecraft:cat_sound_variant", &CAT_SOUND_VARIANT),
    variant("minecraft:cow_variant", &COW_VARIANT, &COW_VARIANT_NETWORK),
    sounds("minecraft:cow_sound_variant", &COW_SOUND_VARIANT),
    variant("minecraft:chicken_variant", &PIG_VARIANT, &PIG_VARIANT_NETWORK),
    sounds("minecraft:chicken_sound_variant", &CHICKEN_SOUND_VARIANT),
    variant("minecraft:zombie_nautilus_variant", &ZOMBIE_NAUTILUS_VARIANT, &ZOMBIE_NAUTILUS_VARIANT_NETWORK),
    RegistryData { validator: Validator::NonEmpty, ..ported("minecraft:painting_variant", &PAINTING_VARIANT) },
    ported("minecraft:sulfur_cube_archetype", &SULFUR_CUBE_ARCHETYPE),
    RegistryData { name: "minecraft:dimension_type", element: &DIMENSION_TYPE, network: Some(&DIMENSION_TYPE_NETWORK), validator: Validator::None, synced: true },
    ported("minecraft:damage_type", &DAMAGE_TYPE),
    ported("minecraft:banner_pattern", &BANNER_PATTERN),
    ported("minecraft:enchantment", &ENCHANTMENT),
    unsynced("minecraft:enchantment_provider", &ENCHANTMENT_PROVIDER),
    ported("minecraft:jukebox_song", &JUKEBOX_SONG),
    ported("minecraft:instrument", &INSTRUMENT),
    ported("minecraft:test_environment", &TEST_ENVIRONMENT),
    ported("minecraft:test_instance", &TEST_INSTANCE),
    ported("minecraft:dialog", &DIALOG_DIRECT),
    ported("minecraft:world_clock", &WORLD_CLOCK),
    RegistryData { name: "minecraft:timeline", element: &TIMELINE, network: Some(&TIMELINE_NETWORK), validator: Validator::Custom(validate_timelines), synced: true },
    unsynced("minecraft:villager_trade", &VILLAGER_TRADE),
    unsynced("minecraft:trade_set", &TRADE_SET),
    ported("minecraft:decorated_pot_pattern", &DECORATED_POT_PATTERN),
    ported("minecraft:block_transformer", &BLOCK_TRANSFORMER),
    ported("minecraft:worldgen/block_state_provider", &STATE_PROVIDER),
    ported("minecraft:block_sound_set", &BLOCK_SOUND_SET),
    ported("minecraft:dispense_behavior", &DISPENSE_BEHAVIOR),
    RegistryData { synced: false, ..ported("minecraft:trial_spawner", &TRIAL_SPAWNER_CONFIG) },
    unsynced("minecraft:worldgen/noise_settings", &NOISE_SETTINGS),
    unsynced("minecraft:worldgen/noise", &NOISE_PARAMETERS),
    unsynced("minecraft:worldgen/density_function", &DENSITY_FUNCTION_DIRECT),
    unsynced("minecraft:worldgen/material_rule", &MATERIAL_RULE_DIRECT),
    unsynced("minecraft:worldgen/material_condition", &MATERIAL_CONDITION_DIRECT),
    unsynced("minecraft:worldgen/carver", &CARVER_DIRECT),
    unsynced("minecraft:worldgen/feature", &FEATURE_DIRECT),
    unsynced("minecraft:worldgen/placed_feature", &PLACED_FEATURE_DIRECT),
    unsynced("minecraft:worldgen/processor_list", &PROCESSOR_LIST_DIRECT),
    unsynced("minecraft:worldgen/structure", &STRUCTURE_DIRECT),
    unsynced("minecraft:worldgen/structure_set", &STRUCTURE_SET_DIRECT),
    unsynced("minecraft:worldgen/template_pool", &TEMPLATE_POOL_DIRECT),
    unsynced("minecraft:worldgen/world_preset", &WORLD_PRESET_DIRECT),
    unsynced("minecraft:worldgen/flat_level_generator_preset", &FLAT_PRESET_DIRECT),
    unsynced("minecraft:worldgen/multi_noise_biome_source_parameter_list", &PARAMETER_LIST_DIRECT),
    unsynced("minecraft:dimension", &LEVEL_STEM),
];

pub static RELOADABLE: [&str; 3] = [
    "minecraft:loot_table",
    "minecraft:predicate",
    "minecraft:item_modifier",
];

impl RegistryData {
    pub fn network_schema(&self) -> &'static Schema {
        self.network.unwrap_or(self.element)
    }
}
