use std::mem;
use std::sync::Arc;

use calcite_physics::BlockEntityShape;
use calcite_data::{Block, BlockState, Direction, FluidType};
use calcite_nbt::Compound;
use calcite_random::{LegacyRandom, RandomSource};
use calcite_world::HeightmapKind as Heightmap;
use calcite_lighting::LightLayer;
use calcite_worldgen::chunk::ChunkEntity;
use calcite_worldgen::feature::defs::FeatureId;
use calcite_worldgen::feature::shape::ShapeLevel;
use calcite_worldgen::feature::traits::FluidKind;
use calcite_worldgen::feature::{FeatureLevel, LevelReader, PosKind, SculkLevel, place_on_any_level};
use calcite_worldgen::providers::Generation;
use calcite_worldgen::template::{Bystanders, Nobody};
use calcite_worldgen::{Biome, HeightmapKind};

use super::block_entities::{Data, LootTable};
use super::blocks::{Pos, UPDATE_LIMIT};
use super::interaction::Effect;
use super::proto::Heightmap as Primed;
use super::templates::TemplateEffect;
use super::{Level, Slot};

const DEFAULT_GEN_DEPTH: i32 = 384;

impl LevelReader for Level {
    fn log_error(&mut self, message: String) {
        crate::log::error(&message);
    }

    fn is_server_level(&self) -> bool {
        true
    }

    fn block_entity_shape(&self, pos: Pos) -> Option<BlockEntityShape> {
        self.block_entity_collision(pos)
    }

    fn block(&self, pos: Pos) -> BlockState {
        Level::block(self, pos)
    }

    fn min_y(&self) -> i32 {
        Level::min_y(self)
    }

    fn max_y(&self) -> i32 {
        Level::max_y(self)
    }

    fn raw_brightness(&self, pos: Pos) -> i32 {
        Level::raw_brightness(self, pos, 0)
    }

    fn height(&self, kind: HeightmapKind, x: i32, z: i32) -> i32 {
        let kind = match kind {
            HeightmapKind::WorldSurface => Heightmap::WorldSurface,
            HeightmapKind::OceanFloor => Heightmap::OceanFloor,
            HeightmapKind::MotionBlocking => Heightmap::MotionBlocking,
            HeightmapKind::MotionBlockingNoLeaves => Heightmap::MotionBlockingNoLeaves,
            HeightmapKind::WorldSurfaceWg => return self.worldgen_height(Primed::WorldSurfaceWg, x, z),
            HeightmapKind::OceanFloorWg => return self.worldgen_height(Primed::OceanFloorWg, x, z),
        };
        Level::height(self, kind, x, z)
    }

    fn biome(&self, pos: Pos) -> Biome {
        self.biome_at(pos).expect("features only read biomes in loaded chunks")
    }

    fn generation(&self) -> Generation {
        Generation {
            min_y: self.dimension_type.min_y,
            depth: self.dimension_type.height,
            sea_level: self.sea_level,
            cell_width: 4,
            cell_height: 8,
        }
    }

    fn seed(&self) -> i64 {
        self.world_seed
    }

    fn gen_depth(&self) -> i32 {
        self.generator.worldgen().map_or(DEFAULT_GEN_DEPTH, |worldgen| worldgen.gen_depth())
    }

    fn block_light(&self, pos: Pos) -> i32 {
        self.brightness(LightLayer::Block, pos)
    }
}

impl Level {
    fn worldgen_height(&self, kind: Primed, x: i32, z: i32) -> i32 {
        match self.chunks.get(&(x >> 4, z >> 4)) {
            Some(Slot::Loaded { chunk, worldgen_heights, .. }) => worldgen_heights.first_available(chunk, kind, x, z),
            None => Level::min_y(self),
        }
    }

    fn set_section_block(&mut self, [x, y, z]: Pos, state: BlockState) {
        let Some(index) = self.section_index(y) else {
            return;
        };
        let Some(Slot::Loaded { chunk, packet, .. }) = self.chunks.get_mut(&(x >> 4, z >> 4)) else {
            return;
        };
        Arc::make_mut(chunk).sections[index].set_block([(x & 15) as usize, (y & 15) as usize, (z & 15) as usize], state);
        *packet = None;
    }

    fn section_index(&self, y: i32) -> Option<usize> {
        (self.min_y()..=self.max_y()).contains(&y).then(|| ((y - self.min_y()) >> 4) as usize)
    }
}

impl ShapeLevel for Level {
    fn schedule_block_tick(&mut self, pos: Pos, block: Block, delay: i32) {
        self.schedule_tick(pos, block, delay);
    }

    fn schedule_fluid_tick(&mut self, pos: Pos, fluid: FluidKind) {
        let kind = FluidType::from_id(fluid as u32).expect("a fluid kind is a registered fluid");
        let delay = self.fluid_tick_delay(kind);
        Level::schedule_fluid_tick(self, pos, kind, delay);
    }

    fn has_block_tick(&self, pos: Pos, block: Block) -> bool {
        self.has_scheduled_tick(pos, block)
    }

    fn reset_geyser_countdown(&mut self, pos: Pos) {
        self.reset_potent_sulfur(pos);
    }

    fn next_int(&mut self, bound: i32) -> i32 {
        self.random.next_int_bounded(bound)
    }

    fn control_input_signal(&self, pos: Pos, direction: Direction, only_diodes: bool) -> i32 {
        Level::control_input_signal(self, pos, direction, only_diodes)
    }

    fn jukebox_playlist_mode(&mut self, pos: Pos) -> bool {
        self.jukebox_in_playlist_mode(pos)
    }

    fn release_bees(&mut self, pos: Pos) {
        self.empty_hive(pos);
    }
}

pub struct Growing<'l> {
    level: &'l mut Level,
    level_random: bool,
    template_entities: Vec<Compound>,
    bystanders: &'l dyn Bystanders,
}

impl Level {
    pub fn grow_feature<T>(&mut self, grow: impl FnOnce(&mut Growing, &mut LegacyRandom) -> T) -> T {
        self.grow_among(&Nobody, grow)
    }

    pub fn grow_among<T>(&mut self, bystanders: &dyn Bystanders, grow: impl FnOnce(&mut Growing, &mut LegacyRandom) -> T) -> T {
        let mut random = mem::replace(&mut *self.random, LegacyRandom::new(0));
        let grown = grow(&mut Growing { level: self, level_random: true, template_entities: Vec::new(), bystanders }, &mut random);
        *self.random = random;
        grown
    }

    pub(in crate::world) fn with_own_random<T>(&mut self, random: &mut LegacyRandom, place: impl FnOnce(&mut Growing, &mut LegacyRandom) -> T) -> T {
        place(&mut Growing { level: self, level_random: false, template_entities: Vec::new(), bystanders: &Nobody }, random)
    }
}

impl<'l> Growing<'l> {
    pub(in crate::world) fn level(&mut self) -> &mut Level {
        self.level
    }

    pub(in crate::world) fn level_ref(&self) -> &Level {
        self.level
    }

    pub(in crate::world) fn bystanders(&self) -> &'l dyn Bystanders {
        self.bystanders
    }

    pub(in crate::world) fn keep_template_entity(&mut self, tag: Compound) {
        self.template_entities.push(tag);
    }

    pub(in crate::world) fn take_template_entities(&mut self) -> Vec<Compound> {
        mem::take(&mut self.template_entities)
    }

    pub(in crate::world) fn with_shared_random<T>(&mut self, random: &mut LegacyRandom, act: impl FnOnce(&mut LegacyRandom) -> T) -> T {
        if self.level_random { act(random) } else { act(&mut self.level.random) }
    }

    pub(in crate::world) fn with_random<T>(&mut self, random: &mut LegacyRandom, act: impl FnOnce(&mut Level) -> T) -> T {
        if !self.level_random {
            return act(self.level);
        }
        mem::swap(&mut *self.level.random, random);
        let result = act(self.level);
        mem::swap(&mut *self.level.random, random);
        result
    }
}

impl LevelReader for Growing<'_> {
    fn log_error(&mut self, message: String) {
        crate::log::error(&message);
    }

    fn is_server_level(&self) -> bool {
        true
    }

    fn block_entity_shape(&self, pos: Pos) -> Option<BlockEntityShape> {
        self.level.block_entity_collision(pos)
    }

    fn block(&self, pos: Pos) -> BlockState {
        Level::block(self.level, pos)
    }

    fn min_y(&self) -> i32 {
        Level::min_y(self.level)
    }

    fn max_y(&self) -> i32 {
        Level::max_y(self.level)
    }

    fn raw_brightness(&self, pos: Pos) -> i32 {
        LevelReader::raw_brightness(self.level, pos)
    }

    fn height(&self, kind: HeightmapKind, x: i32, z: i32) -> i32 {
        LevelReader::height(self.level, kind, x, z)
    }

    fn loading_block(&mut self, pos: Pos) -> BlockState {
        self.level.load_chunk_at(pos);
        Level::block(self.level, pos)
    }

    fn loading_height(&mut self, kind: HeightmapKind, x: i32, z: i32) -> i32 {
        let chunk = (x >> 4, z >> 4);
        if self.level.chunk_map.has_chunk(chunk) {
            self.level.load_chunk(chunk);
        }
        LevelReader::height(self.level, kind, x, z)
    }

    fn biome(&self, pos: Pos) -> Biome {
        LevelReader::biome(self.level, pos)
    }

    fn generation(&self) -> Generation {
        LevelReader::generation(self.level)
    }

    fn seed(&self) -> i64 {
        LevelReader::seed(self.level)
    }

    fn gen_depth(&self) -> i32 {
        LevelReader::gen_depth(self.level)
    }

    fn block_light(&self, pos: Pos) -> i32 {
        LevelReader::block_light(self.level, pos)
    }
}

impl FeatureLevel for Growing<'_> {
    type Random = LegacyRandom;

    fn set_block(&mut self, random: &mut LegacyRandom, pos: Pos, state: BlockState, flags: u32) -> bool {
        self.level.load_chunk_at(pos);
        self.with_random(random, |level| level.set_block(pos, state, flags))
    }

    fn update_shape(
        &mut self,
        random: &mut LegacyRandom,
        state: BlockState,
        pos: Pos,
        direction: Direction,
        neighbor: BlockState,
    ) -> BlockState {
        self.with_random(random, |level| level.update_shape_ticking(state, pos, direction, neighbor))
    }

    fn is_beehive(&mut self, pos: Pos) -> bool {
        self.level.is_beehive(pos)
    }

    fn store_bee(&mut self, pos: Pos, ticks_in_hive: i32) {
        self.level.store_bee(pos, ticks_in_hive);
    }

    fn schedule_tick(&mut self, pos: Pos, block: Block, delay: i32) {
        self.level.schedule_tick(pos, block, delay);
    }

    fn next_level_boolean(&mut self, random: &mut LegacyRandom) -> bool {
        random.next_boolean()
    }

    fn place_feature(&mut self, random: &mut LegacyRandom, feature: FeatureId, origin: Pos) -> bool {
        place_on_any_level(feature, self, random, origin)
    }

    fn mark_for_post_processing(&mut self, [x, y, z]: Pos, kind: PosKind) {
        let class = match kind {
            PosKind::Fixed => "BlockPos",
            PosKind::Mutable => "MutableBlockPos",
        };
        crate::log::warn(&format!("Trying to mark a block for post processing @ {class}{{x={x}, y={y}, z={z}}}, but this operation is not supported."));
    }

    fn destroy_block(&mut self, random: &mut LegacyRandom, pos: Pos) {
        self.with_random(random, |level| level.destroy_block(pos, true, UPDATE_LIMIT));
    }

    fn ensure_can_write(&self, _pos: Pos) -> bool {
        true
    }

    fn set_section_block(&mut self, pos: Pos, state: BlockState) {
        self.level.set_section_block(pos, state);
    }

    fn schedule_fluid_tick(&mut self, pos: Pos, fluid: FluidKind, delay: i32) {
        let kind = FluidType::from_id(fluid as u32).expect("a fluid kind is a registered fluid");
        Level::schedule_fluid_tick(self.level, pos, kind, delay);
    }

    fn add_entity(&mut self, entity: ChunkEntity) {
        self.level.queue_effect(Effect::Template(Box::new(TemplateEffect::Spawn(vec![entity.tag()]))));
    }

    fn set_loot_table(&mut self, pos: Pos, table: &'static str, seed: &mut dyn FnMut() -> i64) {
        if let Some(container) = self.level.block_entity_mut(pos).and_then(|entity| entity.container_mut()) {
            container.loot = Some(LootTable { table: table.to_owned(), seed: seed() });
        }
    }

    fn set_spawner_entity(&mut self, random: &mut LegacyRandom, pos: Pos, entity: fn(&mut LegacyRandom) -> &'static str) -> bool {
        if !self.level.block_entity(pos).is_some_and(|block_entity| matches!(block_entity.data, Data::Spawner(_))) {
            return false;
        }
        let kind = entity(random);
        self.level.set_spawner_entity_drawing(pos, kind, None, random);
        true
    }


    fn set_gateway_exit(&mut self, pos: Pos, exit: Pos, exact: bool) {
        if let Some(Data::Gateway(gateway)) = self.level.block_entity_mut(pos).map(|entity| &mut entity.data) {
            gateway.exit = Some(exit);
            gateway.exact = exact;
            self.level.block_entity_changed(pos);
        }
    }
}

impl SculkLevel for Growing<'_> {
    fn play_sound(&mut self, pos: Pos, event: calcite_data::SoundEvent) {
        self.level.play_sound(event, pos, 1.0, 1.0);
    }

    fn level_event(&mut self, event: i32, pos: Pos, data: i32) {
        self.level.level_event(event, pos, data);
    }

    fn push_entities_up(&mut self, old: BlockState, new: BlockState, pos: Pos) {
        self.level.push_entities_up(old, new, pos);
    }

    fn should_tick_blocks_at(&self, [x, _, z]: Pos) -> bool {
        self.level.chunk_map.in_block_ticking_range((x >> 4, z >> 4))
    }
}
