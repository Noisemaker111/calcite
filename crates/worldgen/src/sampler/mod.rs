mod combine;
mod corners;
mod exact;
mod islands;
mod ops;
mod point;
mod slice;
mod spline;
mod upscale;
mod volume;
mod warp;

pub(crate) use spline::MAX_COORDINATES;

pub(crate) use point::{leaky_relu, squeeze};
pub(crate) use ops::{GradientNode, MapOp, ZipOp, round};
pub(crate) use upscale::{Upscaler, modify_range};
pub(crate) use corners::{CornerColumns, SharedCorners};

use crate::context::{Field, SamplerContext};
use crate::definition::{Axis, Metric};
use crate::volume::Volume;
use crate::noise::{BlendedNoise, NoiseStack, NoiseStackExact, SimplexNoise};

pub type NodeId = u32;

const READS_ALPHA: u8 = 1;
const READS_OFFSET: u8 = 2;
const READS_BEARDIFIER: u8 = 4;
const READS_BLENDER: u8 = 8;

#[derive(Clone, Copy, Debug)]
pub(crate) struct YGate {
    pub(crate) inside: Option<[i32; 2]>,
    pub(crate) outside: f32,
}

impl YGate {
    pub(crate) fn holds(self, y: i32) -> bool {
        self.inside.is_some_and(|[low, high]| y >= low && y <= high)
    }
}

#[derive(Debug)]
pub enum Node {
    Constant(f32),
    Noise {
        noise: u32,
        xz_scale: f64,
        y_scale: f64,
    },
    ShiftedXz {
        shift_x: NodeId,
        shift_z: NodeId,
        noise: u32,
        xz_scale: f64,
        y_scale: f64,
    },
    ShiftedXyz {
        shift: [NodeId; 3],
        noise: u32,
        xz_scale: f64,
        y_scale: f64,
    },
    ShiftB(u32),
    EndIslands {
        full: bool,
    },
    Interpolated {
        input: NodeId,
        cell_width: i32,
        cell_height: i32,
    },
    FlatCache(NodeId),
    WeirdScaledSampler {
        input: NodeId,
        noise: u32,
        mapper: u8,
    },
    Distance([i32; 3], Metric),
    Gradient(GradientNode),
    Map(NodeId, MapOp),
    Zip(NodeId, NodeId, ZipOp),
    External(Field, f32),
    Abs(NodeId),
    Square(NodeId),
    Cube(NodeId),
    LeakyRelu(NodeId, f32),
    Negate(NodeId),
    Squeeze(NodeId),
    Add(NodeId, NodeId),
    ConstAdd(NodeId, f32),
    Sub(NodeId, NodeId),
    ConstSub(f32, NodeId),
    Mul(NodeId, NodeId),
    ConstMul(NodeId, f32),
    Div(NodeId, NodeId),
    ConstDiv(f32, NodeId),
    Min(NodeId, NodeId, f32),
    ConstMin(NodeId, f32),
    Max(NodeId, NodeId, f32),
    ConstMax(NodeId, f32),
    Clamp(NodeId, f32, f32),
    Lerp(NodeId, NodeId, NodeId),
    LerpConstFirst(NodeId, f32, NodeId),
    LerpConstSecond(NodeId, NodeId, f32),
    RangeChoice {
        input: NodeId,
        min: f32,
        max: f32,
        in_range: NodeId,
        out_of_range: NodeId,
    },
    RangeChoiceConst {
        input: NodeId,
        min: f32,
        max: f32,
        in_range: f32,
        out_of_range: f32,
    },
    IntervalSelect {
        input: NodeId,
        thresholds: Box<[f32]>,
        functions: Box<[NodeId]>,
    },
    IntervalSelectSingle {
        input: NodeId,
        threshold: f32,
        below: NodeId,
        above: NodeId,
    },
    Cache {
        id: u32,
        input: NodeId,
    },
    BlendDensity(NodeId),
    Upscale {
        input: NodeId,
        upscaler: Box<Upscaler>,
    },
    UpscaleNearest {
        input: NodeId,
        cells: [i32; 3],
    },
    WarpConst {
        input: NodeId,
        offset: [i32; 3],
    },
    WarpXz {
        input: NodeId,
        offset_x: NodeId,
        offset_z: NodeId,
    },
    Warp {
        input: NodeId,
        offsets: [NodeId; 3],
    },
    SliceX(NodeId, i32),
    SliceY(NodeId, i32),
    SliceZ(NodeId, i32),
    SliceXz(NodeId, i32, i32),
    FindTopSurface {
        density: NodeId,
        upper_bound: NodeId,
        lower_bound: i32,
        cell_height: i32,
    },
    Spline(u32),
}

#[derive(Debug)]
pub enum SplineNode {
    Constant(f32),
    Multipoint {
        coordinate: usize,
        locations: Box<[f32]>,
        values: Box<[SplineNode]>,
        derivatives: Box<[f32]>,
    },
}

#[derive(Debug)]
pub struct SplineProgram {
    pub coordinates: Vec<NodeId>,
    pub root: SplineNode,
}

/// Which seeding call produced each entry of Program::noises, so exact mode can
/// rebuild the same stacks in f64.
#[derive(Clone, Copy, Debug)]
pub(crate) enum NoiseSource {
    Def(u16),
    BlendedMin(BlendedNoise),
    BlendedMax(BlendedNoise),
    BlendedMain(BlendedNoise),
}

#[derive(Debug, Default)]
pub struct Program {
    pub(crate) nodes: Vec<Node>,
    pure: Vec<bool>,
    maskable: Vec<bool>,
    context: Vec<u8>,
    pub(crate) noises: Vec<NoiseStack>,
    pub(crate) splines: Vec<SplineProgram>,
    pub(crate) islands: Option<SimplexNoise>,
    pub(crate) noise_sources: Vec<NoiseSource>,
    /// Exact mode: evaluate in f64 (1.21.1's double semantics) instead of f32.
    /// Assumes no blender/beardifier context (External nodes use their fallback).
    pub(crate) exact: bool,
    pub(crate) exact_seed: Option<(i64, bool)>,
    exact_noises: std::sync::OnceLock<Vec<NoiseStackExact>>,
    /// Per-volume caches for exact Interpolated/FlatCache grids (see sampler/exact.rs).
    pub(crate) exact_ctx: std::sync::Mutex<Option<exact::ExactCtx>>,
}

impl Program {
    pub(crate) fn push(&mut self, node: Node) -> NodeId {
        let id = NodeId::try_from(self.nodes.len()).expect("fewer than 2^32 samplers");
        let pure = self.is_pure(&node);
        let maskable = self.is_maskable(&node);
        let context = self.context_of(&node);
        self.nodes.push(node);
        self.pure.push(pure);
        self.maskable.push(maskable);
        self.context.push(context);
        id
    }

    fn is_maskable(&self, node: &Node) -> bool {
        let maskable = |id: &NodeId| self.maskable[*id as usize];
        match node {
            Node::Noise { .. } => true,
            Node::Abs(input)
            | Node::Square(input)
            | Node::Cube(input)
            | Node::LeakyRelu(input, _)
            | Node::Negate(input)
            | Node::Squeeze(input)
            | Node::Map(input, _)
            | Node::ConstAdd(input, _)
            | Node::ConstSub(_, input)
            | Node::ConstMul(input, _)
            | Node::ConstDiv(_, input)
            | Node::ConstMin(input, _)
            | Node::ConstMax(input, _)
            | Node::Clamp(input, _, _)
            | Node::RangeChoiceConst { input, .. } => maskable(input),
            Node::Add(left, right)
            | Node::Zip(left, right, _)
            | Node::Sub(left, right)
            | Node::Mul(left, right)
            | Node::Div(left, right)
            | Node::Min(left, right, _)
            | Node::Max(left, right, _)
            | Node::LerpConstFirst(left, _, right)
            | Node::LerpConstSecond(left, right, _) => maskable(left) || maskable(right),
            Node::Lerp(alpha, first, second) => maskable(alpha) || maskable(first) || maskable(second),
            Node::RangeChoice {
                input,
                in_range,
                out_of_range,
                ..
            } => maskable(input) || maskable(in_range) || maskable(out_of_range),
            Node::IntervalSelect { input, functions, .. } => maskable(input) || functions.iter().any(maskable),
            Node::IntervalSelectSingle { input, below, above, .. } => {
                maskable(input) || maskable(below) || maskable(above)
            }
            _ => false,
        }
    }

    pub(crate) fn maskable(&self, id: NodeId) -> bool {
        self.maskable[id as usize]
    }

    fn is_pure(&self, node: &Node) -> bool {
        let pure = |id: &NodeId| self.pure[*id as usize];
        match node {
            Node::Constant(_)
            | Node::Noise { .. }
            | Node::ShiftB(_)
            | Node::EndIslands { .. }
            | Node::Distance(..)
            | Node::Gradient(_) => true,
            Node::Interpolated { input, .. } => pure(input),
            Node::FlatCache(input) => pure(input),
            Node::WeirdScaledSampler { input, .. } => pure(input),
            Node::ShiftedXz { shift_x, shift_z, .. } => pure(shift_x) && pure(shift_z),
            Node::ShiftedXyz { shift, .. } => shift.iter().all(pure),
            Node::Abs(input)
            | Node::Square(input)
            | Node::Cube(input)
            | Node::LeakyRelu(input, _)
            | Node::Negate(input)
            | Node::Squeeze(input)
            | Node::Map(input, _)
            | Node::ConstAdd(input, _)
            | Node::ConstSub(_, input)
            | Node::ConstMul(input, _)
            | Node::ConstDiv(_, input)
            | Node::ConstMin(input, _)
            | Node::ConstMax(input, _)
            | Node::Clamp(input, _, _)
            | Node::RangeChoiceConst { input, .. } => pure(input),
            Node::Add(left, right)
            | Node::Zip(left, right, _)
            | Node::Sub(left, right)
            | Node::Mul(left, right)
            | Node::Div(left, right)
            | Node::Min(left, right, _)
            | Node::Max(left, right, _)
            | Node::LerpConstFirst(left, _, right)
            | Node::LerpConstSecond(left, right, _) => pure(left) && pure(right),
            Node::Lerp(alpha, first, second) => pure(alpha) && pure(first) && pure(second),
            Node::RangeChoice {
                input,
                in_range,
                out_of_range,
                ..
            } => pure(input) && pure(in_range) && pure(out_of_range),
            Node::IntervalSelect { input, functions, .. } => pure(input) && functions.iter().all(pure),
            Node::IntervalSelectSingle { input, below, above, .. } => pure(input) && pure(below) && pure(above),
            Node::External(..)
            | Node::Cache { .. }
            | Node::BlendDensity(_)
            | Node::Upscale { .. }
            | Node::UpscaleNearest { .. }
            | Node::WarpConst { .. }
            | Node::WarpXz { .. }
            | Node::Warp { .. }
            | Node::SliceX(..)
            | Node::SliceY(..)
            | Node::SliceZ(..)
            | Node::SliceXz(..)
            | Node::FindTopSurface { .. }
            | Node::Spline(_) => false,
        }
    }

    pub(crate) fn reads_context(&self, ctx: &SamplerContext, id: NodeId, volume: &Volume) -> bool {
        let context = self.context[id as usize];
        let reads = |bit: u8, set: bool| context & bit != 0 && set;
        reads(READS_ALPHA, ctx.field(Field::BlendAlpha).is_some())
            || reads(READS_OFFSET, ctx.field(Field::BlendOffset).is_some())
            || reads(READS_BEARDIFIER, ctx.field(Field::Beardifier).is_some_and(|field| !field.is_zero_in(volume)))
            || reads(READS_BLENDER, ctx.blender().is_some())
    }

    fn context_of(&self, node: &Node) -> u8 {
        let own = match node {
            Node::External(Field::BlendAlpha, _) => READS_ALPHA,
            Node::External(Field::BlendOffset, _) => READS_OFFSET,
            Node::External(Field::Beardifier, _) => READS_BEARDIFIER,
            Node::BlendDensity(_) => READS_BLENDER,
            _ => 0,
        };
        self.inputs(node).into_iter().fold(own, |bits, input| bits | self.context[input as usize])
    }

    fn inputs(&self, node: &Node) -> Vec<NodeId> {
        match node {
            Node::Constant(_) | Node::Noise { .. } | Node::ShiftB(_) | Node::EndIslands { .. } | Node::Distance(..) | Node::Gradient(_) | Node::External(..) => Vec::new(),
            Node::Interpolated { input, .. } => vec![*input],
            Node::FlatCache(input) => vec![*input],
            Node::WeirdScaledSampler { input, .. } => vec![*input],
            Node::ShiftedXz { shift_x, shift_z, .. } => vec![*shift_x, *shift_z],
            Node::ShiftedXyz { shift, .. } => shift.to_vec(),
            Node::Map(input, _)
            | Node::Abs(input)
            | Node::Square(input)
            | Node::Cube(input)
            | Node::LeakyRelu(input, _)
            | Node::Negate(input)
            | Node::Squeeze(input)
            | Node::ConstAdd(input, _)
            | Node::ConstSub(_, input)
            | Node::ConstMul(input, _)
            | Node::ConstDiv(_, input)
            | Node::ConstMin(input, _)
            | Node::ConstMax(input, _)
            | Node::Clamp(input, _, _)
            | Node::RangeChoiceConst { input, .. }
            | Node::Cache { input, .. }
            | Node::BlendDensity(input)
            | Node::Upscale { input, .. }
            | Node::UpscaleNearest { input, .. }
            | Node::WarpConst { input, .. }
            | Node::SliceX(input, _)
            | Node::SliceY(input, _)
            | Node::SliceZ(input, _)
            | Node::SliceXz(input, _, _) => vec![*input],
            Node::Zip(left, right, _)
            | Node::Add(left, right)
            | Node::Sub(left, right)
            | Node::Mul(left, right)
            | Node::Div(left, right)
            | Node::Min(left, right, _)
            | Node::Max(left, right, _)
            | Node::LerpConstFirst(left, _, right)
            | Node::LerpConstSecond(left, right, _) => vec![*left, *right],
            Node::Lerp(alpha, first, second) => vec![*alpha, *first, *second],
            Node::RangeChoice { input, in_range, out_of_range, .. } => vec![*input, *in_range, *out_of_range],
            Node::IntervalSelect { input, functions, .. } => std::iter::once(*input).chain(functions.iter().copied()).collect(),
            Node::IntervalSelectSingle { input, below, above, .. } => vec![*input, *below, *above],
            Node::WarpXz { input, offset_x, offset_z } => vec![*input, *offset_x, *offset_z],
            Node::Warp { input, offsets } => std::iter::once(*input).chain(offsets.iter().copied()).collect(),
            Node::FindTopSurface { density, upper_bound, .. } => vec![*density, *upper_bound],
            Node::Spline(spline) => self.splines[*spline as usize].coordinates.clone(),
        }
    }

    pub(crate) fn y_gate(&self, id: NodeId, [low, high]: [i32; 2]) -> Option<YGate> {
        let Node::RangeChoice { input, min, max, out_of_range, .. } = &self.nodes[id as usize] else { return None };
        let Node::Constant(outside) = self.nodes[*out_of_range as usize] else { return None };
        let mut input = *input;
        while let Node::SliceX(inner, _) | Node::SliceZ(inner, _) | Node::SliceXz(inner, _, _) = &self.nodes[input as usize] {
            input = *inner;
        }
        let Node::Gradient(gradient) = &self.nodes[input as usize] else { return None };
        if gradient.axis != Axis::Y {
            return None;
        }
        let inside = |y: &i32| {
            let value = gradient.compute(*y);
            value >= *min && value < *max
        };
        let first = (low..=high).find(inside);
        let last = (low..=high).rev().find(inside);
        Some(YGate { inside: first.zip(last).map(|(first, last)| [first, last]), outside })
    }

    pub(crate) fn pure(&self, id: NodeId) -> bool {
        self.pure[id as usize]
    }

    pub(crate) fn push_noise(&mut self, noise: NoiseStack) -> u32 {
        let id = u32::try_from(self.noises.len()).expect("fewer than 2^32 noises");
        self.noises.push(noise);
        id
    }

    pub(crate) fn set_exact_seed(&mut self, seed: i64, legacy: bool) {
        self.exact_seed = Some((seed, legacy));
    }

    pub(crate) fn exact_noise(&self, index: u32) -> &NoiseStackExact {
        let stacks = self.exact_noises.get_or_init(|| {
            let (seed, legacy) = self.exact_seed.expect("exact mode needs the program's seed");
            let seeding = crate::seeding::Seeding::new(seed, legacy);
            self.noise_sources
                .iter()
                .map(|source| match source {
                    NoiseSource::Def(def) => seeding.noise_exact(*def),
                    NoiseSource::BlendedMin(noise) => seeding.blended_exact(noise).min_limit,
                    NoiseSource::BlendedMax(noise) => seeding.blended_exact(noise).max_limit,
                    NoiseSource::BlendedMain(noise) => seeding.blended_exact(noise).main,
                })
                .collect()
        });
        &stacks[index as usize]
    }

    fn islands(&self) -> &SimplexNoise {
        self.islands
            .as_ref()
            .expect("end islands are seeded when they are compiled")
    }
}
