use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::compile::{Compiler, Function};
use crate::context::{BufferPool, SamplerContext};
use crate::definition::SettingsDef;
use crate::material::MaterialSystem;
use crate::mth::{chunk_key, floor_f32};
use crate::providers::Generation;
use crate::sampler::{CornerColumns, NodeId, Program, SharedCorners};
use crate::seeding::{Positional, Seeding};
use crate::sampler::YGate;
use crate::volume::Volume;

pub struct SpawnBound {
    pub function: Function,
    pub min: i64,
    pub max: i64,
}

pub struct RandomState {
    seed: i64,
    program: Program,
    router: [Function; 8],
    aquifers: Option<[Function; 6]>,
    aquifer_random: Positional,
    materials: MaterialSystem,
    spawn_target: Vec<Vec<SpawnBound>>,
    anchors: Generation,
    buffer_pools: Mutex<Vec<BufferPool>>,
    corners: SharedCorners,
    column_levels: Mutex<HashMap<(NodeId, i64), i32>>,
    usage: Mutex<Usage>,
}

#[derive(Default)]
struct Usage {
    contexts: usize,
    idle_since: Option<Instant>,
}

const AQUIFER_RANDOM: &str = "minecraft:aquifer";
const CHUNK_SURFACE_LEVEL: usize = 6;
const FINAL_DENSITY: usize = 7;
const MAX_BUFFER_POOLS: usize = 16;
const KEPT_COLUMN_LEVELS: usize = 1 << 16;
const IDLE_TRIM: Duration = Duration::from_secs(30);

impl RandomState {
    pub fn new(seed: i64, settings: &SettingsDef) -> RandomState {
        let anchors = Generation {
            min_y: settings.min_y,
            depth: settings.height,
            sea_level: settings.sea_level,
            cell_width: settings.cell_width,
            cell_height: settings.cell_height,
        };
        RandomState::for_level(seed, settings, anchors)
    }

    pub fn for_level(seed: i64, settings: &SettingsDef, anchors: Generation) -> RandomState {
        let seeding = Seeding::new(seed, settings.legacy_random_source);
        let mut compiler = Compiler::new(&seeding, anchors);
        let mut compile = |def| compiler.compile(def);
        let router = settings.router.map(&mut compile);
        let aquifers = settings.aquifers.map(|aquifers| aquifers.map(&mut compile));
        let materials = MaterialSystem::new(&seeding, &mut compiler, settings, router[CHUNK_SURFACE_LEVEL]);
        let spawn_target = settings
            .spawn_target
            .iter()
            .map(|point| point.iter().map(|bound| SpawnBound { function: compiler.compile(bound.function), min: bound.min, max: bound.max }).collect())
            .collect();
        let mut program = compiler.finish();
        program.set_exact_seed(seed, settings.legacy_random_source);
        RandomState {
            seed,
            program,
            router,
            aquifers,
            aquifer_random: seeding.random_factory(AQUIFER_RANDOM),
            materials,
            spawn_target,
            anchors,
            buffer_pools: Mutex::new(Vec::new()),
            corners: SharedCorners::default(),
            column_levels: Mutex::new(HashMap::new()),
            usage: Mutex::new(Usage::default()),
        }
    }

    pub fn cached_context<'c>(&self) -> SamplerContext<'c> {
        let mut usage = self.usage();
        usage.contexts += 1;
        usage.idle_since = None;
        drop(usage);
        let pool = self.buffer_pools.lock().expect("no thread panics holding the pools").pop();
        let mut ctx = SamplerContext::cached_in(pool.unwrap_or_default());
        ctx.share_corners(SharedCorners::clone(&self.corners));
        ctx
    }

    pub fn release_context(&self, ctx: SamplerContext) {
        let pool = ctx.into_pool();
        let mut pools = self.buffer_pools.lock().expect("no thread panics holding the pools");
        if pools.len() < MAX_BUFFER_POOLS {
            pools.push(pool);
        }
        drop(pools);
        let mut usage = self.usage();
        usage.contexts -= 1;
        if usage.contexts == 0 {
            usage.idle_since = Some(Instant::now());
        }
    }

    pub fn trim_if_idle(&self) -> bool {
        let mut usage = self.usage();
        if usage.idle_since.is_none_or(|since| since.elapsed() < IDLE_TRIM) {
            return false;
        }
        usage.idle_since = None;
        *self.buffer_pools.lock().expect("no thread panics holding the pools") = Vec::new();
        *self.corners.lock().expect("no thread panics holding the corners") = CornerColumns::default();
        *self.kept_levels() = HashMap::new();
        true
    }

    fn usage(&self) -> std::sync::MutexGuard<'_, Usage> {
        self.usage.lock().expect("no thread panics holding the generation usage")
    }

    pub fn seed(&self) -> i64 {
        self.seed
    }

    pub fn anchors(&self) -> Generation {
        self.anchors
    }

    pub fn router(&self) -> &[Function; 8] {
        &self.router
    }

    pub fn aquifers(&self) -> Option<&[Function; 6]> {
        self.aquifers.as_ref()
    }

    pub fn climate(&self) -> [Function; 6] {
        [0, 1, 2, 3, 4, 5].map(|index| self.router[index])
    }

    pub fn final_density(&self) -> Function {
        self.router[FINAL_DENSITY]
    }

    /// Exact mode: evaluate density in f64 with Java's operation order (1.21.1
    /// semantics) instead of the f32 pipeline. Assumes no blender/beardifier.
    pub fn set_exact(&mut self, exact: bool) {
        self.program.exact = exact;
    }

    pub fn aquifer_random(&self) -> Positional {
        self.aquifer_random
    }

    pub fn spawn_target(&self) -> &[Vec<SpawnBound>] {
        &self.spawn_target
    }

    pub fn materials(&self) -> &MaterialSystem {
        &self.materials
    }

    pub fn sample(&self, ctx: &mut SamplerContext, function: Function, x: i32, y: i32, z: i32) -> f32 {
        self.program.sample(ctx, function.node, x, y, z)
    }

    pub(crate) fn column_level(&self, ctx: &mut SamplerContext, function: Function, [x, z]: [i32; 2]) -> i32 {
        let point = Volume::blocks([1, 1, 1], [x, 0, z]);
        let shared = !self.program.reads_context(ctx, function.node, &point) && !ctx.volumes_cover(x, z);
        let key = (function.node, chunk_key(x, z));
        if shared && let Some(&level) = self.kept_levels().get(&key) {
            return level;
        }
        let level = floor_f32(self.sample(ctx, function, x, 0, z));
        if shared {
            let mut levels = self.kept_levels();
            if levels.len() >= KEPT_COLUMN_LEVELS {
                levels.clear();
            }
            levels.insert(key, level);
        }
        level
    }

    fn kept_levels(&self) -> std::sync::MutexGuard<'_, HashMap<(NodeId, i64), i32>> {
        self.column_levels.lock().expect("no thread panics holding the column levels")
    }

    pub(crate) fn y_gate(&self, function: Function, heights: [i32; 2]) -> Option<YGate> {
        self.program.y_gate(function.node, heights)
    }

    pub fn sample_volume(&self, ctx: &mut SamplerContext, function: Function, out: &mut [f32], volume: &Volume) {
        assert!(out.len() == volume.len(), "the buffer doesn't fit the volume");
        self.program.sample_volume(ctx, function.node, out, volume);
    }
}
