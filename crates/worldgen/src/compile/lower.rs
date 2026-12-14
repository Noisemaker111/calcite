use std::collections::HashMap;

use crate::compile::Compiler;
use crate::compile::ir::{Ir, IrId, SplineIr};
use crate::context::Field;
use crate::compile::lower_ops::unary_node;
use crate::definition::{Axis, Binary, UpscaleMode};
use crate::noise::BlendedNoise;
use crate::sampler::{GradientNode, MAX_COORDINATES, Node, NodeId, SplineNode, SplineProgram, Upscaler};

impl Compiler<'_> {
    pub(super) fn lower(&mut self, id: IrId) -> NodeId {
        if let Some(&node) = self.lowered.get(&id) {
            return node;
        }
        let node = match self.arena.get(id).clone() {
            Ir::Constant(value) => self.program.push(Node::Constant(f32::from_bits(value))),
            Ir::Noise {
                noise,
                xz_scale,
                y_scale,
                shift,
            } => self.lower_noise(noise, [xz_scale, y_scale].map(f64::from_bits), shift),
            Ir::ShiftA(noise) => self.lower_shift(noise, 0.0),
            Ir::Shift(noise) => self.lower_shift(noise, 0.25),
            Ir::ShiftB(noise) => {
                let noise = self.noise(noise);
                self.program.push(Node::ShiftB(noise))
            }
            Ir::EndIslands => {
                if self.program.islands.is_none() {
                    self.program.islands = Some(self.seeding.end_islands());
                }
                self.program.push(Node::EndIslands { full: false })
            }
            Ir::EndIslandsFull => {
                if self.program.islands.is_none() {
                    self.program.islands = Some(self.seeding.end_islands());
                }
                self.program.push(Node::EndIslands { full: true })
            }
            Ir::Interpolated(input) => {
                let input = self.lower(input);
                self.program.push(Node::Interpolated {
                    input,
                    cell_width: self.anchors.cell_width,
                    cell_height: self.anchors.cell_height,
                })
            }
            Ir::FlatCache(input) => {
                let input = self.lower(input);
                self.program.push(Node::FlatCache(input))
            }
            Ir::WeirdScaledSampler { input, noise, mapper } => {
                let input = self.lower(input);
                let noise = self.noise(noise);
                self.program.push(Node::WeirdScaledSampler { input, noise, mapper })
            }
            Ir::Distance(point, metric) => self.program.push(Node::Distance(point, metric)),
            Ir::Gradient {
                axis,
                tiling,
                from,
                to,
                from_value,
                to_value,
            } => {
                let from_value = f32::from_bits(from_value);
                let span = to.wrapping_sub(from);
                self.program.push(Node::Gradient(GradientNode {
                    axis,
                    tiling,
                    from,
                    to,
                    from_value,
                    factor: (f32::from_bits(to_value) - from_value) / span as f32,
                }))
            }
            Ir::BlendAlpha => self.program.push(Node::External(Field::BlendAlpha, 1.0)),
            Ir::BlendOffset => self.program.push(Node::External(Field::BlendOffset, 0.0)),
            Ir::Beardifier => self.program.push(Node::External(Field::Beardifier, 0.0)),
            Ir::Unary(unary, input) => {
                let input = self.lower(input);
                self.program.push(unary_node(unary, input))
            }
            Ir::Round { rounding, input, multiple } => self.lower_round(rounding, input, multiple),
            Ir::Pow(base, exponent) => self.lower_pow(base, exponent),
            Ir::Binary(binary, left, right) => self.lower_binary(binary, left, right),
            Ir::Clamp { input, min, max } => {
                let range = self.arena.range(input);
                let (min, max) = (f32::from_bits(min), f32::from_bits(max));
                let input = self.lower(input);
                if min <= range.min && max >= range.max {
                    input
                } else if max >= range.max {
                    self.program.push(Node::ConstMax(input, min))
                } else if min <= range.min {
                    self.program.push(Node::ConstMin(input, max))
                } else {
                    self.program.push(Node::Clamp(input, min, max))
                }
            }
            Ir::Lerp([alpha, first, second]) => {
                let alpha_node = self.lower(alpha);
                let first_node = self.lower(first);
                let second_node = self.lower(second);
                let node = match (self.constant(first), self.constant(second)) {
                    (Some(first), _) => Node::LerpConstFirst(alpha_node, first, second_node),
                    (None, Some(second)) => Node::LerpConstSecond(alpha_node, first_node, second),
                    (None, None) => Node::Lerp(alpha_node, first_node, second_node),
                };
                self.program.push(node)
            }
            Ir::RangeChoice {
                input,
                min,
                max,
                in_range,
                out_of_range,
            } => {
                let input = self.lower(input);
                let (min, max) = (f32::from_bits(min), f32::from_bits(max));
                let node = match (self.constant(in_range), self.constant(out_of_range)) {
                    (Some(in_range), Some(out_of_range)) => Node::RangeChoiceConst {
                        input,
                        min,
                        max,
                        in_range,
                        out_of_range,
                    },
                    _ => Node::RangeChoice {
                        input,
                        min,
                        max,
                        in_range: self.lower(in_range),
                        out_of_range: self.lower(out_of_range),
                    },
                };
                self.program.push(node)
            }
            Ir::IntervalSelect {
                input,
                thresholds,
                functions,
            } => {
                let input = self.lower(input);
                let node = if let [threshold] = thresholds[..] {
                    Node::IntervalSelectSingle {
                        input,
                        threshold: f32::from_bits(threshold),
                        below: self.lower(functions[0]),
                        above: self.lower(functions[functions.len() - 1]),
                    }
                } else {
                    Node::IntervalSelect {
                        input,
                        thresholds: thresholds.iter().map(|bits| f32::from_bits(*bits)).collect(),
                        functions: functions.iter().map(|function| self.lower(*function)).collect(),
                    }
                };
                self.program.push(node)
            }
            Ir::BlendDensity(input) => {
                let input = self.lower(input);
                self.program.push(Node::BlendDensity(input))
            }
            Ir::Upscale { input, axes } => {
                let input = self.lower(input);
                let node = if axes.iter().all(|axis| axis.mode == UpscaleMode::NearestNeighbor) {
                    Node::UpscaleNearest { input, cells: axes.map(|axis| axis.cell_size) }
                } else {
                    Node::Upscale { input, upscaler: Box::new(Upscaler::new(axes)) }
                };
                self.program.push(node)
            }
            Ir::DomainWarp { input, offsets } => self.lower_domain_warp(input, offsets),
            Ir::Slice {
                axis,
                coordinate,
                input,
            } => self.lower_slice(axis, coordinate, input),
            Ir::FindTopSurface {
                density,
                upper_bound,
                lower_bound,
                cell_height,
            } => {
                let density = self.lower(density);
                let upper_bound = self.lower(upper_bound);
                let surface = self.program.push(Node::FindTopSurface {
                    density,
                    upper_bound,
                    lower_bound,
                    cell_height,
                });
                self.program.push(Node::SliceY(surface, 0))
            }
            Ir::OldBlendedNoise(scales) => {
                let [xz_scale, y_scale, xz_factor, y_factor, smear] = scales.map(f64::from_bits);
                self.lower_blended(&BlendedNoise {
                    xz_scale,
                    y_scale,
                    xz_factor,
                    y_factor,
                    smear,
                })
            }
            Ir::Spline(spline) => self.lower_spline(&spline),
            Ir::Cache(cache) => {
                let input = self.lower(self.prepared[cache as usize].input);
                self.program.push(Node::Cache { id: cache, input })
            }
        };
        self.lowered.insert(id, node);
        node
    }

    pub(super) fn constant(&self, id: IrId) -> Option<f32> {
        self.arena.get(id).constant()
    }

    fn noise(&mut self, noise: u16) -> u32 {
        if let Some(&index) = self.noises.get(&noise) {
            return index;
        }
        let index = self.program.push_noise(self.seeding.noise(noise));
        self.program.noise_sources.push(crate::sampler::NoiseSource::Def(noise));
        self.noises.insert(noise, index);
        index
    }

    fn lower_noise(&mut self, noise: u16, [xz_scale, y_scale]: [f64; 2], shift: [IrId; 3]) -> NodeId {
        let noise = self.noise(noise);
        let zero = |compiler: &Self, id: IrId| compiler.constant(id).map(f32::to_bits) == Some(0);
        if shift.iter().all(|&shift| zero(self, shift)) {
            return self.program.push(Node::Noise {
                noise,
                xz_scale,
                y_scale,
            });
        }
        let shift_x = self.lower(shift[0]);
        let shift_z = self.lower(shift[2]);
        if zero(self, shift[1]) {
            return self.program.push(Node::ShiftedXz {
                shift_x,
                shift_z,
                noise,
                xz_scale,
                y_scale,
            });
        }
        let shift_y = self.lower(shift[1]);
        self.program.push(Node::ShiftedXyz {
            shift: [shift_x, shift_y, shift_z],
            noise,
            xz_scale,
            y_scale,
        })
    }

    fn lower_shift(&mut self, noise: u16, y_scale: f64) -> NodeId {
        let noise = self.noise(noise);
        let input = self.program.push(Node::Noise {
            noise,
            xz_scale: 0.25,
            y_scale,
        });
        self.program.push(Node::ConstMul(input, 4.0))
    }

    fn lower_binary(&mut self, binary: Binary, left: IrId, right: IrId) -> NodeId {
        let left_node = self.lower(left);
        let right_node = self.lower(right);
        let (left_constant, right_constant) = (self.constant(left), self.constant(right));
        let (left_range, right_range) = (self.arena.range(left), self.arena.range(right));
        let node = match binary {
            Binary::Add => match (left_constant, right_constant) {
                (Some(value), _) => Node::ConstAdd(right_node, value),
                (None, Some(value)) => Node::ConstAdd(left_node, value),
                (None, None) => Node::Add(left_node, right_node),
            },
            Binary::Sub => match (left_constant, right_constant) {
                (Some(value), _) => Node::ConstSub(value, right_node),
                (None, Some(value)) => Node::ConstAdd(left_node, -value),
                (None, None) => Node::Sub(left_node, right_node),
            },
            Binary::Mul => match (left_constant, right_constant) {
                (Some(value), _) => Node::ConstMul(right_node, value),
                (None, Some(value)) => Node::ConstMul(left_node, value),
                (None, None) => Node::Mul(left_node, right_node),
            },
            Binary::Div => match (left_constant, right_constant) {
                (Some(value), _) => Node::ConstDiv(value, right_node),
                (None, Some(value)) => Node::ConstMul(left_node, 1.0 / value),
                (None, None) => Node::Div(left_node, right_node),
            },
            Binary::Min => {
                if left_range.max < right_range.min {
                    return left_node;
                }
                if right_range.max < left_range.min {
                    return right_node;
                }
                match (left_constant, right_constant) {
                    (Some(value), _) => Node::ConstMin(right_node, value),
                    (None, Some(value)) => Node::ConstMin(left_node, value),
                    (None, None) => Node::Min(left_node, right_node, right_range.min),
                }
            }
            Binary::Max => {
                if left_range.min > right_range.max {
                    return left_node;
                }
                if right_range.min > left_range.max {
                    return right_node;
                }
                match (left_constant, right_constant) {
                    (Some(value), _) => Node::ConstMax(right_node, value),
                    (None, Some(value)) => Node::ConstMax(left_node, value),
                    (None, None) => Node::Max(left_node, right_node, right_range.max),
                }
            }
        };
        self.program.push(node)
    }

    fn lower_slice(&mut self, axis: Axis, coordinate: i32, input: IrId) -> NodeId {
        let node = match (axis, self.arena.get(input).clone()) {
            (
                Axis::X,
                Ir::Slice {
                    axis: Axis::Z,
                    coordinate: z,
                    input,
                },
            ) => Node::SliceXz(self.lower(input), coordinate, z),
            (
                Axis::Z,
                Ir::Slice {
                    axis: Axis::X,
                    coordinate: x,
                    input,
                },
            ) => Node::SliceXz(self.lower(input), x, coordinate),
            (Axis::X, _) => Node::SliceX(self.lower(input), coordinate),
            (Axis::Y, _) => Node::SliceY(self.lower(input), coordinate),
            (Axis::Z, _) => Node::SliceZ(self.lower(input), coordinate),
        };
        self.program.push(node)
    }

    fn lower_blended(&mut self, noise: &BlendedNoise) -> NodeId {
        let fbm = self.seeding.blended(noise);
        let xz = noise.xz_multiplier();
        let y = noise.y_multiplier();
        let min_limit = self.program.push_noise(fbm.min_limit);
        self.program.noise_sources.push(crate::sampler::NoiseSource::BlendedMin(*noise));
        let max_limit = self.program.push_noise(fbm.max_limit);
        self.program.noise_sources.push(crate::sampler::NoiseSource::BlendedMax(*noise));
        let main = self.program.push_noise(fbm.main);
        self.program.noise_sources.push(crate::sampler::NoiseSource::BlendedMain(*noise));
        let min_node = self.program.push(Node::Noise {
            noise: min_limit,
            xz_scale: xz,
            y_scale: y,
        });
        let max_node = self.program.push(Node::Noise {
            noise: max_limit,
            xz_scale: xz,
            y_scale: y,
        });
        let main_node = self.program.push(Node::Noise {
            noise: main,
            xz_scale: xz / noise.xz_factor,
            y_scale: y / noise.y_factor,
        });
        let shifted = self.program.push(Node::ConstAdd(main_node, 0.5));
        let choice = self.program.push(Node::Clamp(shifted, 0.0, 1.0));
        self.program.push(Node::Lerp(choice, min_node, max_node))
    }

    fn lower_spline(&mut self, spline: &SplineIr) -> NodeId {
        let mut coordinates = Vec::new();
        let mut indices = HashMap::new();
        let root = self.lower_spline_node(spline, &mut coordinates, &mut indices);
        assert!(
            coordinates.len() <= MAX_COORDINATES,
            "a spline has {} distinct coordinates, more than {MAX_COORDINATES}",
            coordinates.len()
        );
        let index = u32::try_from(self.program.splines.len()).expect("fewer than 2^32 splines");
        self.program.splines.push(SplineProgram { coordinates, root });
        self.program.push(Node::Spline(index))
    }

    fn lower_spline_node(
        &mut self,
        spline: &SplineIr,
        coordinates: &mut Vec<NodeId>,
        indices: &mut HashMap<IrId, usize>,
    ) -> SplineNode {
        let (coordinate, points) = match spline {
            SplineIr::Constant(value) => return SplineNode::Constant(f32::from_bits(*value)),
            SplineIr::Multipoint { coordinate, points } => (*coordinate, points),
        };
        let coordinate = match indices.get(&coordinate) {
            Some(&index) => index,
            None => {
                let index = coordinates.len();
                indices.insert(coordinate, index);
                coordinates.push(self.lower(coordinate));
                index
            }
        };
        SplineNode::Multipoint {
            coordinate,
            locations: points.iter().map(|point| f32::from_bits(point.location)).collect(),
            values: points
                .iter()
                .map(|point| self.lower_spline_node(&point.value, coordinates, indices))
                .collect(),
            derivatives: points.iter().map(|point| f32::from_bits(point.derivative)).collect(),
        }
    }
}
