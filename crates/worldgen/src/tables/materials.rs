use std::collections::HashMap;

use calcite_registries::LoadedRegistry;
use calcite_registries::codecs::block_states::state;
use calcite_registries::codecs::materials::{MATERIAL_CONDITION_DIRECT, MATERIAL_RULE_DIRECT};
use calcite_registries::value::Value;

use crate::biome::Biome;
use crate::definition::{Anchor, ConditionDef, ConditionId, OreVeinDef, OreVeinLegacyDef, RuleDef, RuleId};
use crate::tables::density::Density;
use crate::tables::leak;
use crate::tags::IdSet;

const BIOMES: &str = "minecraft:worldgen/biome";

pub struct Materials<'r> {
    rule_ids: HashMap<&'r str, RuleId>,
    condition_ids: HashMap<&'r str, ConditionId>,
    pub rules: Vec<Option<RuleDef>>,
    pub conditions: Vec<Option<ConditionDef>>,
    pub ore_veins: Vec<OreVeinDef>,
    pub ore_veins_legacy: Vec<OreVeinLegacyDef>,
}

impl<'r> Materials<'r> {
    pub fn new(rules: &'r LoadedRegistry, conditions: &'r LoadedRegistry, density: &mut Density) -> Materials<'r> {
        let ids = |registry: &'r LoadedRegistry| registry.entries.iter().enumerate().map(|(index, entry)| (entry.id.as_str(), index as u16)).collect();
        let mut materials = Materials {
            rule_ids: ids(rules),
            condition_ids: ids(conditions),
            rules: rules.entries.iter().map(|_| None).collect(),
            conditions: conditions.entries.iter().map(|_| None).collect(),
            ore_veins: Vec::new(),
            ore_veins_legacy: Vec::new(),
        };
        for (index, entry) in conditions.entries.iter().enumerate() {
            materials.conditions[index] = Some(materials.condition_body(&entry.value, density));
        }
        for (index, entry) in rules.entries.iter().enumerate() {
            materials.rules[index] = Some(materials.rule_body(&entry.value, density));
        }
        materials
    }

    pub fn rule(&mut self, value: &Value, density: &mut Density) -> RuleId {
        match value {
            Value::Reference(id) => *self.rule_ids.get(id.as_str()).unwrap_or_else(|| panic!("the material rule {id} is bound")),
            Value::Inline(direct) => {
                let rule = self.rule_body(direct, density);
                self.rules.push(Some(rule));
                (self.rules.len() - 1) as RuleId
            }
            other => panic!("a material rule is a reference or inline, not {other:?}"),
        }
    }

    fn condition(&mut self, value: &Value, density: &mut Density) -> ConditionId {
        match value {
            Value::Reference(id) => *self.condition_ids.get(id.as_str()).unwrap_or_else(|| panic!("the material condition {id} is bound")),
            Value::Inline(direct) => {
                let condition = self.condition_body(direct, density);
                self.conditions.push(Some(condition));
                (self.conditions.len() - 1) as ConditionId
            }
            other => panic!("a material condition is a reference or inline, not {other:?}"),
        }
    }

    fn rule_body(&mut self, value: &Value, density: &mut Density) -> RuleDef {
        let (index, body) = value.case();
        match MATERIAL_RULE_DIRECT.case_name(index) {
            "minecraft:block" => RuleDef::Block(state(body.at(0))),
            "minecraft:bandlands" => RuleDef::Bandlands,
            "minecraft:sequence" => RuleDef::Sequence(leak::slice(body.at(0).items().iter().map(|rule| self.rule(rule, density)).collect())),
            "minecraft:condition" => RuleDef::Condition { if_true: self.condition(body.at(0), density), then_run: self.rule(body.at(1), density) },
            "minecraft:ore_vein_legacy" => {
                self.ore_veins_legacy.push(OreVeinLegacyDef {
                    toggle: density.function(body.at(0)),
                    ridged: density.function(body.at(1)),
                    gap: density.function(body.at(2)),
                });
                RuleDef::OreVeinLegacy((self.ore_veins_legacy.len() - 1) as u16)
            }
            _ => {
                self.ore_veins.push(OreVeinDef {
                    ore: state(body.at(0)),
                    raw_ore: state(body.at(1)),
                    filler: state(body.at(2)),
                    raw_ore_chance: body.at(3).float(),
                    density: density.function(body.at(4)),
                    richness: density.function(body.at(5)),
                    filler_gap: density.function(body.at(6)),
                });
                RuleDef::OreVein((self.ore_veins.len() - 1) as u16)
            }
        }
    }

    fn condition_body(&mut self, value: &Value, density: &mut Density) -> ConditionDef {
        let (index, body) = value.case();
        match MATERIAL_CONDITION_DIRECT.case_name(index) {
            "minecraft:biome" => ConditionDef::Biome(biome_set(body.at(0))),
            "minecraft:noise_threshold" => ConditionDef::NoiseThreshold {
                noise: density.noise(&Value::Reference(body.at(0).text().to_owned())),
                min: body.at(1).double(),
                max: body.at(2).double(),
                is_3d: body.at(3).boolean(),
            },
            "minecraft:vertical_gradient" => ConditionDef::VerticalGradient {
                random: leak::text(body.at(0).text()),
                true_at_and_below: anchor(body.at(1)),
                false_at_and_above: anchor(body.at(2)),
            },
            "minecraft:y_above" => ConditionDef::YAbove {
                anchor: anchor(body.at(0)),
                surface_depth_multiplier: body.at(1).int(),
                add_stone_depth: body.at(2).boolean(),
            },
            "minecraft:water" => ConditionDef::Water {
                offset: body.at(0).int(),
                surface_depth_multiplier: body.at(1).int(),
                add_stone_depth: body.at(2).boolean(),
            },
            "minecraft:temperature" => ConditionDef::Temperature,
            "minecraft:not" => ConditionDef::Not(self.condition(body.at(0), density)),
            "minecraft:hole" => ConditionDef::Hole,
            "minecraft:steep" => ConditionDef::Steep,
            "minecraft:above_preliminary_surface" => ConditionDef::AbovePreliminarySurface,
            _ => ConditionDef::StoneDepth {
                offset: body.at(0).int(),
                add_surface_depth: body.at(1).boolean(),
                secondary_depth_range: body.at(2).int(),
                ceiling: body.at(3).text() == "ceiling",
            },
        }
    }
}

pub fn anchor(value: &Value) -> Anchor {
    let (kind, body) = value.case();
    let offset = body.at(0).int();
    match kind {
        0 => Anchor::Absolute(offset),
        1 => Anchor::AboveBottom(offset),
        2 => Anchor::BelowTop(offset),
        _ => Anchor::RelativeToSeaLevel(offset),
    }
}

pub fn biome_set(value: &Value) -> IdSet<Biome> {
    match value {
        Value::TagSet(tag) => IdSet::tagged(BIOMES, tag, |id| id as Biome),
        Value::Direct(items) | Value::List(items) => IdSet::Listed(leak::slice(items.iter().map(|item| crate::biome::biome(item.text())).collect())),
        other => panic!("a biome set is a tag or a list, not {other:?}"),
    }
}

