mod carvers;
mod density;
pub mod features;
pub mod leak;
mod materials;
mod noises;
mod processors;
mod settings;
pub mod structures;
pub mod values;

use std::sync::OnceLock;

use calcite_nbt::Compound;
use calcite_registries::{LoadedRegistry, level_stems, registry, vanilla_registries};

use crate::definition::{BiomeDef, CarverDef, ConditionDef, Def, DensityFunctionDef, NoiseDef, OreVeinDef, OreVeinLegacyDef, RuleDef, SettingsDef};
use density::Density;
use features::{FeatureTables, Sources};
use materials::Materials;
use processors::Processors;
use crate::template::processor::Processor;
use structures::{StructureSources, StructureTables, structure_tables};

pub use materials::anchor;

pub struct Tables {
    pub noises: Vec<NoiseDef>,
    pub defs: Vec<Def>,
    pub functions: Vec<DensityFunctionDef>,
    pub settings: Vec<SettingsDef>,
    pub inline_settings: Vec<(Compound, usize)>,
    pub rules: Vec<RuleDef>,
    pub conditions: Vec<ConditionDef>,
    pub ore_veins: Vec<OreVeinDef>,
    pub ore_veins_legacy: Vec<OreVeinLegacyDef>,
    pub carvers: Vec<CarverDef>,
    pub biomes: Vec<BiomeDef>,
    pub features: FeatureTables,
    pub processors: Vec<Vec<Processor>>,
    pub structures: StructureTables,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

pub fn install(registries: &[LoadedRegistry]) {
    if TABLES.set(build(registries)).is_err() {
        panic!("the worldgen registries are installed once per process, before any chunk generates");
    }
}

pub fn tables() -> &'static Tables {
    TABLES.get_or_init(|| build(vanilla_registries()))
}

fn build(registries: &[LoadedRegistry]) -> Tables {
    let functions = registry(registries, "minecraft:worldgen/density_function");
    let mut density = Density::new(registry(registries, "minecraft:worldgen/noise"), functions);
    let function_defs = density.registry(functions);
    let mut materials = Materials::new(
        registry(registries, "minecraft:worldgen/material_rule"),
        registry(registries, "minecraft:worldgen/material_condition"),
        &mut density,
    );
    let mut carvers = carvers::Carvers::new(registry(registries, "minecraft:worldgen/carver"));
    let biomes = carvers.biomes(registry(registries, "minecraft:worldgen/biome"));
    let mut processors = Processors::new(registry(registries, "minecraft:worldgen/processor_list"));
    let sources = Sources {
        features: registry(registries, "minecraft:worldgen/feature"),
        placed: registry(registries, "minecraft:worldgen/placed_feature"),
        providers: registry(registries, "minecraft:worldgen/block_state_provider"),
        biomes: registry(registries, "minecraft:worldgen/biome"),
    };
    let structure_sources = StructureSources {
        structures: registry(registries, "minecraft:worldgen/structure"),
        sets: registry(registries, "minecraft:worldgen/structure_set"),
        pools: registry(registries, "minecraft:worldgen/template_pool"),
        biomes: registry(registries, "minecraft:worldgen/biome"),
    };
    let (features, structures) = features::feature_tables(sources, &mut processors, |builder| structure_tables(structure_sources, builder, &mut density));
    let mut settings = settings::noise_settings(registry(registries, "minecraft:worldgen/noise_settings"), &mut density, &mut materials);
    let mut inline_settings = Vec::new();
    for (compound, def) in settings::inline_noise_settings(level_stems(registries), &mut density, &mut materials) {
        inline_settings.push((compound, settings.len()));
        settings.push(def);
    }
    Tables {
        noises: density.noises,
        defs: density.defs,
        functions: function_defs,
        settings,
        inline_settings,
        rules: materials.rules.into_iter().map(|rule| rule.expect("every material rule is converted")).collect(),
        conditions: materials.conditions.into_iter().map(|condition| condition.expect("every material condition is converted")).collect(),
        ore_veins: materials.ore_veins,
        ore_veins_legacy: materials.ore_veins_legacy,
        carvers: carvers.defs,
        biomes,
        features,
        processors: processors.lists,
        structures,
    }
}
