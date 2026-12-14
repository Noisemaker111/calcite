use calcite_data::BlockState;

use crate::feature::defs::{FloatDef, HeightDef, IntDef};
use crate::biome::Biome;
use crate::tables::tables;
use crate::tags::IdSet;

pub type DefId = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    pub fn bit(self) -> u8 {
        match self {
            Axis::X => 1,
            Axis::Y => 2,
            Axis::Z => 4,
        }
    }

    pub fn choose(self, x: i32, y: i32, z: i32) -> i32 {
        match self {
            Axis::X => x,
            Axis::Y => y,
            Axis::Z => z,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Unary {
    Abs,
    Square,
    Cube,
    HalfNegative,
    QuarterNegative,
    Negate,
    Squeeze,
    Sqrt,
    Reciprocal,
    Log,
    Sign,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rounding {
    Floor,
    Round,
    Ceil,
    Truncate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Metric {
    Euclidean,
    EuclideanSquared,
    Manhattan,
    Chebyshev,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tiling {
    ClampToEdge,
    Repeat,
    MirroredRepeat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UpscaleMode {
    NearestNeighbor,
    InterpolateLinear,
    InterpolateCosine,
    InterpolateCubic,
    BSplineCubic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UpscaleAxis {
    pub mode: UpscaleMode,
    pub cell_size: i32,
}

#[derive(Clone, Copy, Debug)]
pub enum GradientCoordinate {
    Absolute(i32),
    Anchor(Anchor),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}

#[derive(Debug)]
pub enum Def {
    Constant(f32),
    Reference(u16),
    Noise {
        noise: u16,
        xz_scale: f64,
        y_scale: f64,
        shift: [DefId; 3],
    },
    ShiftA(u16),
    ShiftB(u16),
    Shift(u16),
    EndIslands,
    // 1.21.1's end_islands: the full island height (central island included), unlike
    // 26.4's end_outer_islands above.
    EndIslandsFull,
    DistanceToPoint {
        point: [i32; 3],
        metric: Metric,
    },
    Gradient {
        axis: Axis,
        tiling: Tiling,
        from: GradientCoordinate,
        to: GradientCoordinate,
        from_value: f32,
        to_value: f32,
    },
    BlendAlpha,
    BlendOffset,
    Beardifier,
    Unary(Unary, DefId),
    Binary(Binary, DefId, DefId),
    Round {
        rounding: Rounding,
        input: DefId,
        multiple: DefId,
    },
    Pow {
        base: DefId,
        exponent: DefId,
    },
    Clamp {
        input: DefId,
        min: f32,
        max: f32,
    },
    Lerp {
        alpha: DefId,
        first: DefId,
        second: DefId,
    },
    RangeChoice {
        input: DefId,
        min: f32,
        max: f32,
        in_range: DefId,
        out_of_range: DefId,
    },
    IntervalSelect {
        input: DefId,
        thresholds: &'static [f32],
        functions: &'static [DefId],
    },
    Cache(DefId),
    // 1.21.1 cache markers (removed by 26.4): value-identical to their input during a
    // chunk fill, except FlatCache, which samples its input at y=0 on the quart grid.
    CacheOnce(DefId),
    Cache2d(DefId),
    CacheAllInCell(DefId),
    FlatCache(DefId),
    // 1.21.1's interpolated marker: trilinear interpolation of its input sampled at
    // cell corners (removed by 26.4, whose fill samples the router pointwise).
    Interpolated(DefId),
    // 1.21.1's weird_scaled_sampler (removed by 26.4): rarity(input) *
    // |noise(x/rarity, y/rarity, z/rarity)|, rarity from the quantized mapper.
    WeirdScaledSampler {
        input: DefId,
        noise: u16,
        mapper: u8,
    },
    BlendDensity(DefId),
    Upscale {
        input: DefId,
        axes: [UpscaleAxis; 3],
    },
    DomainWarp {
        input: DefId,
        offsets: [DefId; 3],
    },
    Slice {
        axis: Axis,
        coordinate: i32,
        input: DefId,
    },
    FindTopSurface {
        density: DefId,
        upper_bound: DefId,
        lower_bound: i32,
        cell_height: i32,
    },
    OldBlendedNoise {
        xz_scale: f64,
        y_scale: f64,
        xz_factor: f64,
        y_factor: f64,
        smear: f64,
    },
    Spline(SplineDef),
}

#[derive(Debug)]
pub enum SplineDef {
    Constant(f32),
    Multipoint {
        coordinate: DefId,
        points: &'static [SplinePoint],
    },
}

#[derive(Debug)]
pub struct SplinePoint {
    pub location: f32,
    pub value: SplineDef,
    pub derivative: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalization {
    Disabled,
    Enabled,
    Legacy,
}

#[derive(Debug)]
pub struct NoiseDef {
    pub name: &'static str,
    pub first_octave: i32,
    pub base_amplitude: f64,
    pub octave_count: i32,
    pub normalize: Normalization,
    pub amplitudes: &'static [f64],
}

#[derive(Debug)]
pub struct DensityFunctionDef {
    pub name: &'static str,
    pub def: DefId,
}

#[derive(Debug)]
pub struct SettingsDef {
    pub name: &'static str,
    pub min_y: i32,
    pub height: i32,
    // Interpolation cell size in blocks (1.21.1's size_horizontal/size_vertical x4;
    // 4x8 when the data carries neither, as 26.4's does).
    pub cell_width: i32,
    pub cell_height: i32,
    pub sea_level: i32,
    pub default_fluid: BlockState,
    pub legacy_random_source: bool,
    pub disable_mob_generation: bool,
    pub router: [DefId; 8],
    pub aquifers: Option<[DefId; 6]>,
    pub material_rule: RuleId,
    pub spawn_target: &'static [&'static [SpawnParameter]],
}

pub type RuleId = u16;
pub type ConditionId = u16;

#[derive(Debug)]
pub enum RuleDef {
    Block(BlockState),
    Bandlands,
    Sequence(&'static [RuleId]),
    Condition { if_true: ConditionId, then_run: RuleId },
    OreVein(u16),
    OreVeinLegacy(u16),
}

#[derive(Debug)]
pub struct OreVeinDef {
    pub ore: BlockState,
    pub raw_ore: BlockState,
    pub filler: BlockState,
    pub raw_ore_chance: f32,
    pub density: DefId,
    pub richness: DefId,
    pub filler_gap: DefId,
}

/// 1.21.1's OreVeinifier inputs (copper when toggle > 0, iron otherwise; the vein
/// types' blocks and y ranges are constants of that class).
#[derive(Debug)]
pub struct OreVeinLegacyDef {
    pub toggle: DefId,
    pub ridged: DefId,
    pub gap: DefId,
}

#[derive(Clone, Copy, Debug)]
pub enum Anchor {
    Absolute(i32),
    AboveBottom(i32),
    BelowTop(i32),
    RelativeToSeaLevel(i32),
}

#[derive(Debug)]
pub enum ConditionDef {
    Biome(IdSet<Biome>),
    NoiseThreshold { noise: u16, min: f64, max: f64, is_3d: bool },
    VerticalGradient { random: &'static str, true_at_and_below: Anchor, false_at_and_above: Anchor },
    YAbove { anchor: Anchor, surface_depth_multiplier: i32, add_stone_depth: bool },
    Water { offset: i32, surface_depth_multiplier: i32, add_stone_depth: bool },
    Temperature,
    StoneDepth { offset: i32, add_surface_depth: bool, secondary_depth_range: i32, ceiling: bool },
    Not(ConditionId),
    Hole,
    Steep,
    AbovePreliminarySurface,
}

#[derive(Debug)]
pub struct BiomeDef {
    pub name: &'static str,
    pub temperature: f32,
    pub frozen: bool,
    pub carvers: BiomeCarvers,
}

#[derive(Debug)]
pub enum BiomeCarvers {
    Listed(&'static [u16]),
    Tagged(&'static str),
}

pub struct CaveDef {
    pub probability: f32,
    pub y: HeightDef,
    pub count: IntDef,
    pub thickness: FloatDef,
    pub weird_thickness_bias: bool,
    pub room_vertical_radius_multiplier: FloatDef,
    pub horizontal_radius_multiplier: FloatDef,
    pub vertical_radius_multiplier: FloatDef,
    pub start_vertical_radius_multiplier: FloatDef,
    pub floor_level: FloatDef,
}

pub struct CanyonDef {
    pub probability: f32,
    pub y: HeightDef,
    pub vertical_rotation: FloatDef,
    pub distance_factor: FloatDef,
    pub thickness: FloatDef,
    pub width_smoothness: i32,
    pub horizontal_radius_factor: FloatDef,
    pub vertical_radius_default_factor: f32,
    pub vertical_radius_center_factor: f32,
    pub y_scale: FloatDef,
}

pub enum CarverDef {
    Cave(CaveDef),
    Canyon(CanyonDef),
}

#[derive(Debug)]
pub struct ClimateEntry {
    pub space: [[i64; 2]; 7],
    pub biome: u16,
}

#[derive(Debug)]
pub struct ClimatePreset {
    pub name: &'static str,
    pub entries: &'static [ClimateEntry],
}

#[derive(Debug)]
pub struct SpawnParameter {
    pub function: DefId,
    pub min: i64,
    pub max: i64,
}

include!(concat!(env!("OUT_DIR"), "/worldgen.rs"));

pub fn noises() -> &'static [NoiseDef] {
    &tables().noises
}

pub fn defs() -> &'static [Def] {
    &tables().defs
}

pub fn density_functions() -> &'static [DensityFunctionDef] {
    &tables().functions
}

pub fn material_rules() -> &'static [RuleDef] {
    &tables().rules
}

pub fn material_conditions() -> &'static [ConditionDef] {
    &tables().conditions
}

pub fn ore_veins() -> &'static [OreVeinDef] {
    &tables().ore_veins
}

pub fn ore_veins_legacy() -> &'static [OreVeinLegacyDef] {
    &tables().ore_veins_legacy
}

pub fn carvers() -> &'static [CarverDef] {
    &tables().carvers
}

pub fn biome_defs() -> &'static [BiomeDef] {
    &tables().biomes
}

pub fn settings(name: &str) -> Option<&'static SettingsDef> {
    tables().settings.iter().find(|settings| settings.name == name)
}

pub fn inline_settings(compound: &calcite_nbt::Compound) -> Option<&'static SettingsDef> {
    let tables = tables();
    tables.inline_settings.iter().find(|(known, _)| known == compound).map(|(_, index)| &tables.settings[*index])
}

pub fn noise_index(name: &str) -> Option<u16> {
    noises().iter().position(|noise| noise.name == name).map(|index| index as u16)
}
