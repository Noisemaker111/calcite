use calcite_data::BlockState;
use calcite_random::{PositionalRandomFactory, RandomSource};

use crate::definition::{ConditionDef, ConditionId, material_conditions, material_rules, RuleDef, RuleId};
use crate::material::context::{BiomeAnswer, Context};
use crate::material::state;
use crate::mth::{clamped_map_f64, map_f64};
use crate::temperature::warm_enough_to_rain;

impl Context<'_, '_> {
    pub(crate) fn apply_span(&mut self, rule: RuleId) -> (Option<BlockState>, i32) {
        self.pending_ores.clear();
        let mut low = self.bottom_y;
        let block = self.apply(rule, &mut low);
        for at in 0..self.pending_ores.len() {
            let slot = self.pending_ores[at];
            if let Some(y) = self.highest_ore_in(slot, [low, self.block_y - 1]) {
                low = y + 1;
            }
        }
        (block, low)
    }

    fn apply(&mut self, rule: RuleId, low: &mut i32) -> Option<BlockState> {
        match &material_rules()[usize::from(rule)] {
            RuleDef::Block(state) => Some(*state),
            RuleDef::Bandlands => {
                *low = self.block_y;
                Some(self.system.band(self.block_x, self.block_y, self.block_z))
            }
            RuleDef::Sequence(children) => children.iter().find_map(|&child| self.apply(child, low)),
            RuleDef::Condition { if_true, then_run } => {
                if self.test(*if_true, low) {
                    self.apply(*then_run, low)
                } else {
                    None
                }
            }
            RuleDef::OreVein(def) => self.ore_vein(*def, low),
            RuleDef::OreVeinLegacy(def) => {
                *low = self.block_y;
                self.ore_vein_legacy(*def)
            }
        }
    }

    // 1.21.1's OreVeinifier as a material rule: copper when toggle > 0, iron otherwise,
    // each confined to its y range with the edge roundoff and per-position random.
    fn ore_vein_legacy(&mut self, def: u16) -> Option<BlockState> {
        let system = self.system;
        let vein = &system.ore_veins_legacy[system.ore_vein_legacy(def)];
        let (toggle_fn, ridged_fn, gap_fn) = (vein.toggle, vein.ridged, vein.gap);
        let toggle = f64::from(self.sample(toggle_fn));
        let (ore, raw, filler, min_y, max_y) = if toggle > 0.0 {
            (state("minecraft:copper_ore"), state("minecraft:raw_copper_block"), state("minecraft:granite"), 0, 50)
        } else {
            (state("minecraft:deepslate_iron_ore"), state("minecraft:raw_iron_block"), state("minecraft:tuff"), -60, -8)
        };
        let y = self.block_y;
        let edge = (max_y - y).min(y - min_y);
        if edge < 0 {
            return None;
        }
        if toggle.abs() + clamped_map_f64(f64::from(edge), 0.0, 20.0, -0.2, 0.0) < 0.4 {
            return None;
        }
        let mut random = system.ore_random.at(self.block_x, y, self.block_z);
        if random.next_float() > 0.7 {
            return None;
        }
        if f64::from(self.sample(ridged_fn)) >= 0.0 {
            return None;
        }
        let richness = clamped_map_f64(toggle.abs(), 0.4, 0.6, 0.1, 0.3);
        if f64::from(random.next_float()) < richness && f64::from(self.sample(gap_fn)) > -0.3 {
            Some(if random.next_float() < 0.02 { raw } else { ore })
        } else {
            Some(filler)
        }
    }

    fn ore_vein(&mut self, def: u16, low: &mut i32) -> Option<BlockState> {
        let system = self.system;
        let slot = system.ore_vein(def);
        let vein = &system.ore_veins[slot];
        let density = self.ore_density(slot, 0);
        if density <= 0.0 {
            self.pending_ores.push(slot);
            return None;
        }
        *low = self.block_y;
        let mut random = system.ore_random.at(self.block_x, self.block_y, self.block_z);
        if random.next_float() > density {
            return None;
        }
        let richness = self.ore_density(slot, 1);
        if random.next_float() < richness && self.sample(vein.filler_gap) < 0.0 {
            Some(if random.next_float() < vein.raw_ore_chance { vein.raw_ore } else { vein.ore })
        } else {
            Some(vein.filler)
        }
    }

    fn test(&mut self, condition: ConditionId, low: &mut i32) -> bool {
        let y = self.block_y;
        let (value, holds_down_to) = match &material_conditions()[usize::from(condition)] {
            ConditionDef::Biome(_) => match self.biome_answers[usize::from(condition)] {
                BiomeAnswer::Never => (false, i32::MIN),
                BiomeAnswer::Always => (true, i32::MIN),
                BiomeAnswer::Lookup => {
                    let biome = self.biome();
                    let value = self.biome_masks[usize::from(condition)].has(biome);
                    let mut bottom = y;
                    while bottom > *low && self.biome_masks[usize::from(condition)].has(self.biome_at(bottom - 1)) == value {
                        bottom -= 1;
                    }
                    (value, bottom)
                }
            },
            ConditionDef::NoiseThreshold { noise, min, max, is_3d } => {
                let value = self.noise(*noise, *is_3d);
                (value >= *min && value <= *max, if *is_3d { y } else { i32::MIN })
            }
            ConditionDef::VerticalGradient { true_at_and_below, false_at_and_above, .. } => {
                let true_at = self.resolve(*true_at_and_below);
                let false_at = self.resolve(*false_at_and_above);
                if y <= true_at {
                    (true, i32::MIN)
                } else if y >= false_at {
                    (false, false_at)
                } else {
                    let probability = map_f64(f64::from(y), f64::from(true_at), f64::from(false_at), 1.0, 0.0);
                    let factory = self.system.gradient_randoms[usize::from(condition)]
                        .as_ref()
                        .expect("every reachable gradient is prepared");
                    (f64::from(factory.at(self.block_x, y, self.block_z).next_float()) < probability, y)
                }
            }
            ConditionDef::YAbove { anchor, surface_depth_multiplier, add_stone_depth } => {
                let threshold = self.resolve(*anchor) + self.surface_depth * surface_depth_multiplier;
                rising(y, *add_stone_depth, self.stone_above, threshold)
            }
            ConditionDef::Water { offset, surface_depth_multiplier, add_stone_depth } => {
                if self.water_height == i32::MIN {
                    (true, i32::MIN)
                } else {
                    let threshold = self.water_height + offset + self.surface_depth * surface_depth_multiplier;
                    rising(y, *add_stone_depth, self.stone_above, threshold)
                }
            }
            ConditionDef::StoneDepth { offset, add_surface_depth, secondary_depth_range, ceiling } => {
                let surface_depth = if *add_surface_depth { self.surface_depth } else { 0 };
                let secondary = if *secondary_depth_range == 0 {
                    0
                } else {
                    map_f64(self.surface_secondary(), -1.0, 1.0, 0.0, f64::from(*secondary_depth_range)) as i32
                };
                let limit = 1 + offset + surface_depth + secondary;
                if *ceiling {
                    let value = self.stone_below <= limit;
                    (value, if value { i32::MIN } else { y - self.stone_below + limit + 1 })
                } else {
                    let value = self.stone_above <= limit;
                    (value, if value { y - (limit - self.stone_above) } else { i32::MIN })
                }
            }
            ConditionDef::Not(inner) => (!self.test(*inner, low), i32::MIN),
            ConditionDef::Hole => (self.surface_depth <= 0, i32::MIN),
            ConditionDef::Temperature => {
                let position = [self.block_x, y, self.block_z];
                (!warm_enough_to_rain(self.biome(), position, self.system.sea_level), y)
            }
            ConditionDef::Steep => (self.gradient_x <= -4 || self.gradient_z >= 4, i32::MIN),
            ConditionDef::AbovePreliminarySurface => {
                let level = self.min_surface_level();
                let value = y >= level;
                (value, if value { level } else { i32::MIN })
            }
        };
        *low = (*low).max(holds_down_to);
        value
    }
}

fn rising(y: i32, add_stone_depth: bool, stone_above: i32, threshold: i32) -> (bool, i32) {
    if add_stone_depth {
        return (y + stone_above >= threshold, i32::MIN);
    }
    let value = y >= threshold;
    (value, if value { threshold } else { i32::MIN })
}
