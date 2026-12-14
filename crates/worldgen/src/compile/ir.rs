use std::collections::HashMap;

use crate::definition::{Axis, Binary, Metric, Rounding, Tiling, Unary, UpscaleAxis};
use crate::interval::Interval;

pub type IrId = u32;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Ir {
    Constant(u32),
    Noise {
        noise: u16,
        xz_scale: u64,
        y_scale: u64,
        shift: [IrId; 3],
    },
    ShiftA(u16),
    ShiftB(u16),
    Shift(u16),
    EndIslands,
    EndIslandsFull,
    Distance([i32; 3], Metric),
    Gradient {
        axis: Axis,
        tiling: Tiling,
        from: i32,
        to: i32,
        from_value: u32,
        to_value: u32,
    },
    BlendAlpha,
    BlendOffset,
    Beardifier,
    Unary(Unary, IrId),
    Binary(Binary, IrId, IrId),
    Round {
        rounding: Rounding,
        input: IrId,
        multiple: IrId,
    },
    Pow(IrId, IrId),
    Clamp {
        input: IrId,
        min: u32,
        max: u32,
    },
    Lerp([IrId; 3]),
    RangeChoice {
        input: IrId,
        min: u32,
        max: u32,
        in_range: IrId,
        out_of_range: IrId,
    },
    IntervalSelect {
        input: IrId,
        thresholds: Vec<u32>,
        functions: Vec<IrId>,
    },
    BlendDensity(IrId),
    Interpolated(IrId),
    FlatCache(IrId),
    WeirdScaledSampler {
        input: IrId,
        noise: u16,
        mapper: u8,
    },
    Upscale {
        input: IrId,
        axes: [UpscaleAxis; 3],
    },
    DomainWarp {
        input: IrId,
        offsets: [IrId; 3],
    },
    Slice {
        axis: Axis,
        coordinate: i32,
        input: IrId,
    },
    FindTopSurface {
        density: IrId,
        upper_bound: IrId,
        lower_bound: i32,
        cell_height: i32,
    },
    OldBlendedNoise([u64; 5]),
    Spline(SplineIr),
    Cache(u32),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SplineIr {
    Constant(u32),
    Multipoint {
        coordinate: IrId,
        points: Vec<SplinePointIr>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SplinePointIr {
    pub location: u32,
    pub value: SplineIr,
    pub derivative: u32,
}

impl Ir {
    pub fn constant(&self) -> Option<f32> {
        match self {
            Ir::Constant(bits) => Some(f32::from_bits(*bits)),
            _ => None,
        }
    }

    pub fn map_children(&self, mut map: impl FnMut(IrId) -> IrId) -> Ir {
        match self {
            Ir::Noise {
                noise,
                xz_scale,
                y_scale,
                shift,
            } => Ir::Noise {
                noise: *noise,
                xz_scale: *xz_scale,
                y_scale: *y_scale,
                shift: shift.map(&mut map),
            },
            Ir::Unary(unary, input) => Ir::Unary(*unary, map(*input)),
            Ir::Round { rounding, input, multiple } => {
                let input = map(*input);
                Ir::Round { rounding: *rounding, input, multiple: map(*multiple) }
            }
            Ir::Pow(base, exponent) => {
                let base = map(*base);
                Ir::Pow(base, map(*exponent))
            }
            Ir::Binary(binary, left, right) => {
                let left = map(*left);
                Ir::Binary(*binary, left, map(*right))
            }
            Ir::Clamp { input, min, max } => Ir::Clamp {
                input: map(*input),
                min: *min,
                max: *max,
            },
            Ir::Lerp(children) => Ir::Lerp(children.map(&mut map)),
            Ir::RangeChoice {
                input,
                min,
                max,
                in_range,
                out_of_range,
            } => {
                let input = map(*input);
                let in_range = map(*in_range);
                Ir::RangeChoice {
                    input,
                    min: *min,
                    max: *max,
                    in_range,
                    out_of_range: map(*out_of_range),
                }
            }
            Ir::IntervalSelect {
                input,
                thresholds,
                functions,
            } => {
                let input = map(*input);
                Ir::IntervalSelect {
                    input,
                    thresholds: thresholds.clone(),
                    functions: functions.iter().map(|function| map(*function)).collect(),
                }
            }
            Ir::BlendDensity(input) => Ir::BlendDensity(map(*input)),
            Ir::Interpolated(input) => Ir::Interpolated(map(*input)),
            Ir::FlatCache(input) => Ir::FlatCache(map(*input)),
            Ir::WeirdScaledSampler { input, noise, mapper } => Ir::WeirdScaledSampler { input: map(*input), noise: *noise, mapper: *mapper },
            Ir::Upscale { input, axes } => Ir::Upscale { input: map(*input), axes: *axes },
            Ir::DomainWarp { input, offsets } => {
                let input = map(*input);
                Ir::DomainWarp { input, offsets: offsets.map(&mut map) }
            }
            Ir::Slice {
                axis,
                coordinate,
                input,
            } => Ir::Slice {
                axis: *axis,
                coordinate: *coordinate,
                input: map(*input),
            },
            Ir::FindTopSurface {
                density,
                upper_bound,
                lower_bound,
                cell_height,
            } => {
                let density = map(*density);
                Ir::FindTopSurface {
                    density,
                    upper_bound: map(*upper_bound),
                    lower_bound: *lower_bound,
                    cell_height: *cell_height,
                }
            }
            Ir::Spline(spline) => Ir::Spline(map_spline(spline, &mut map)),
            leaf => leaf.clone(),
        }
    }
}

fn map_spline(spline: &SplineIr, map: &mut impl FnMut(IrId) -> IrId) -> SplineIr {
    match spline {
        SplineIr::Constant(value) => SplineIr::Constant(*value),
        SplineIr::Multipoint { coordinate, points } => SplineIr::Multipoint {
            coordinate: map(*coordinate),
            points: points
                .iter()
                .map(|point| SplinePointIr {
                    location: point.location,
                    value: map_spline(&point.value, map),
                    derivative: point.derivative,
                })
                .collect(),
        },
    }
}

pub fn for_each_coordinate(spline: &SplineIr, visit: &mut impl FnMut(IrId)) {
    if let SplineIr::Multipoint { coordinate, points } = spline {
        visit(*coordinate);
        for point in points {
            for_each_coordinate(&point.value, visit);
        }
    }
}

pub struct Facts {
    pub range: Interval,
    pub axes: u8,
}

#[derive(Default)]
pub struct Arena {
    nodes: Vec<Ir>,
    facts: Vec<Facts>,
    ids: HashMap<Ir, IrId>,
}

impl Arena {
    pub fn get(&self, id: IrId) -> &Ir {
        &self.nodes[id as usize]
    }

    pub fn range(&self, id: IrId) -> Interval {
        self.facts[id as usize].range
    }

    pub fn axes(&self, id: IrId) -> u8 {
        self.facts[id as usize].axes
    }

    pub fn find(&self, ir: &Ir) -> Option<IrId> {
        self.ids.get(ir).copied()
    }

    pub fn insert(&mut self, ir: Ir, facts: Facts) -> IrId {
        let id = IrId::try_from(self.nodes.len()).expect("fewer than 2^32 functions");
        self.nodes.push(ir.clone());
        self.facts.push(facts);
        self.ids.insert(ir, id);
        id
    }
}
