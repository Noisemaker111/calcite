use calcite_nbt::{Compound, Tag};
use calcite_registries::codecs::block_states::state;
use calcite_registries::codecs::noise_settings::NOISE_SETTINGS;
use calcite_registries::codecs::presets::CHUNK_GENERATOR;
use calcite_registries::schema::Schema;
use calcite_registries::value::Value;
use calcite_registries::{LoadedRegistry, encode};

use crate::definition::{SettingsDef, SpawnParameter};
use crate::tables::density::Density;
use crate::tables::leak;
use crate::tables::materials::Materials;

const QUANTIZATION: f32 = 10000.0;
const NOISE: &str = "minecraft:noise";
const INLINE: &str = "inline/";

pub fn noise_settings(registry: &LoadedRegistry, density: &mut Density, materials: &mut Materials) -> Vec<SettingsDef> {
    registry.entries.iter().map(|entry| settings(&entry.id, &entry.value, density, materials)).collect()
}

pub fn inline_noise_settings<'v>(
    stems: impl Iterator<Item = &'v Value>,
    density: &mut Density,
    materials: &mut Materials,
) -> Vec<(Compound, SettingsDef)> {
    let mut found: Vec<(Compound, SettingsDef)> = Vec::new();
    for stem in stems {
        let Some(Value::Inline(inline)) = noise_settings_of(stem) else {
            continue;
        };
        let Tag::Compound(compound) = encode(&NOISE_SETTINGS, inline) else {
            panic!("noise settings encode to a compound");
        };
        if found.iter().any(|(known, _)| *known == compound) {
            continue;
        }
        let name = format!("{INLINE}{}", found.len());
        found.push((compound, settings(&name, inline, density, materials)));
    }
    found
}

fn noise_settings_of(stem: &Value) -> Option<&Value> {
    let Schema::Dispatch(generators) = &CHUNK_GENERATOR else {
        panic!("chunk generators are dispatched by type");
    };
    let (index, generator) = stem.at(1).case();
    (generators.cases[index as usize].name == NOISE).then(|| generator.at(1))
}

fn settings(name: &str, value: &Value, density: &mut Density, materials: &mut Materials) -> SettingsDef {
    let noise = value.at(0);
    let router = value.at(2);
    SettingsDef {
        name: leak::text(name),
        min_y: noise.at(0).int(),
        height: noise.at(1).int(),
        cell_width: noise.field(2).map_or(4, |size| size.int() * 4),
        cell_height: noise.field(3).map_or(8, |size| size.int() * 4),
        sea_level: value.at(5).int(),
        default_fluid: state(value.at(1)),
        legacy_random_source: value.at(8).boolean(),
        disable_mob_generation: value.at(6).boolean(),
        router: std::array::from_fn(|field| density.function(router.at(field))),
        aquifers: value.field(7).map(|aquifers| std::array::from_fn(|field| density.function(aquifers.at(field)))),
        material_rule: materials.rule(value.at(3), density),
        spawn_target: leak::slice(value.at(4).items().iter().map(|point| spawn_point(point, density)).collect()),
    }
}

fn spawn_point(point: &Value, density: &mut Density) -> &'static [SpawnParameter] {
    let Value::Map(parameters) = point else {
        panic!("a spawn target point is a map, not {point:?}");
    };
    leak::slice(
        parameters
            .iter()
            .map(|(function, range)| {
                let bounds = range.items();
                SpawnParameter {
                    function: density.function(function),
                    min: quantize(bounds[0].float()),
                    max: quantize(bounds[1].float()),
                }
            })
            .collect(),
    )
}

fn quantize(value: f32) -> i64 {
    (value * QUANTIZATION) as i64
}
