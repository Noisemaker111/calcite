use crate::compile::ir::{Ir, IrId, SplineIr, SplinePointIr};
use crate::compile::{ALL_AXES, Compiler, Prepared};
use crate::definition::{Axis, defs, density_functions, Def, DefId, GradientCoordinate, SplineDef};
use crate::interval::Interval;

impl Compiler<'_> {
    pub(super) fn inline(&mut self, def: DefId) -> IrId {
        if let Some(&id) = self.inlined.get(&def) {
            return id;
        }
        let ir = match &defs()[def as usize] {
            Def::Reference(index) => {
                let target = density_functions()[*index as usize].def;
                assert!(
                    !matches!(defs()[target as usize], Def::Reference(_)),
                    "{} only references another density function",
                    density_functions()[*index as usize].name
                );
                let id = self.inline(target);
                self.inlined.insert(def, id);
                return id;
            }
            Def::Cache(input) | Def::CacheOnce(input) | Def::Cache2d(input) | Def::CacheAllInCell(input) => {
                let id = self.reuse_or_prepare(*input);
                self.inlined.insert(def, id);
                return id;
            }
            Def::Constant(value) => Ir::Constant(value.to_bits()),
            Def::Noise {
                noise,
                xz_scale,
                y_scale,
                shift,
            } => Ir::Noise {
                noise: *noise,
                xz_scale: xz_scale.to_bits(),
                y_scale: y_scale.to_bits(),
                shift: shift.map(|shift| self.inline(shift)),
            },
            Def::ShiftA(noise) => Ir::ShiftA(*noise),
            Def::ShiftB(noise) => Ir::ShiftB(*noise),
            Def::Shift(noise) => Ir::Shift(*noise),
            Def::EndIslands => Ir::EndIslands,
            Def::EndIslandsFull => Ir::EndIslandsFull,
            Def::Interpolated(input) => Ir::Interpolated(self.inline(*input)),
            Def::FlatCache(input) => Ir::FlatCache(self.inline(*input)),
            Def::WeirdScaledSampler { input, noise, mapper } => Ir::WeirdScaledSampler { input: self.inline(*input), noise: *noise, mapper: *mapper },
            Def::DistanceToPoint { point, metric } => Ir::Distance(*point, *metric),
            Def::Gradient {
                axis,
                tiling,
                from,
                to,
                from_value,
                to_value,
            } => {
                let from = self.resolve(*from);
                let to = self.resolve(*to);
                Ir::Gradient {
                    axis: *axis,
                    tiling: *tiling,
                    from,
                    to: if from == to { from.wrapping_add(1) } else { to },
                    from_value: from_value.to_bits(),
                    to_value: to_value.to_bits(),
                }
            }
            Def::BlendAlpha => Ir::BlendAlpha,
            Def::BlendOffset => Ir::BlendOffset,
            Def::Beardifier => Ir::Beardifier,
            Def::Unary(unary, input) => Ir::Unary(*unary, self.inline(*input)),
            Def::Round { rounding, input, multiple } => {
                let input = self.inline(*input);
                Ir::Round { rounding: *rounding, input, multiple: self.inline(*multiple) }
            }
            Def::Pow { base, exponent } => {
                let base = self.inline(*base);
                Ir::Pow(base, self.inline(*exponent))
            }
            Def::Binary(binary, left, right) => {
                let left = self.inline(*left);
                Ir::Binary(*binary, left, self.inline(*right))
            }
            Def::Clamp { input, min, max } => Ir::Clamp {
                input: self.inline(*input),
                min: min.to_bits(),
                max: max.to_bits(),
            },
            Def::Lerp {
                alpha,
                first,
                second,
            } => Ir::Lerp([*alpha, *first, *second].map(|child| self.inline(child))),
            Def::RangeChoice {
                input,
                min,
                max,
                in_range,
                out_of_range,
            } => {
                let input = self.inline(*input);
                let in_range = self.inline(*in_range);
                Ir::RangeChoice {
                    input,
                    min: min.to_bits(),
                    max: max.to_bits(),
                    in_range,
                    out_of_range: self.inline(*out_of_range),
                }
            }
            Def::IntervalSelect {
                input,
                thresholds,
                functions,
            } => {
                let input = self.inline(*input);
                Ir::IntervalSelect {
                    input,
                    thresholds: thresholds.iter().map(|threshold| threshold.to_bits()).collect(),
                    functions: functions.iter().map(|function| self.inline(*function)).collect(),
                }
            }
            Def::BlendDensity(input) => Ir::BlendDensity(self.inline(*input)),
            Def::Upscale { input, axes } => Ir::Upscale { input: self.inline(*input), axes: *axes },
            Def::DomainWarp { input, offsets } => {
                let input = self.inline(*input);
                Ir::DomainWarp { input, offsets: offsets.map(|offset| self.inline(offset)) }
            }
            Def::Slice {
                axis,
                coordinate,
                input,
            } => Ir::Slice {
                axis: *axis,
                coordinate: *coordinate,
                input: self.inline(*input),
            },
            Def::FindTopSurface {
                density,
                upper_bound,
                lower_bound,
                cell_height,
            } => {
                let density = self.inline(*density);
                Ir::FindTopSurface {
                    density,
                    upper_bound: self.inline(*upper_bound),
                    lower_bound: *lower_bound,
                    cell_height: *cell_height,
                }
            }
            Def::OldBlendedNoise {
                xz_scale,
                y_scale,
                xz_factor,
                y_factor,
                smear,
            } => Ir::OldBlendedNoise([*xz_scale, *y_scale, *xz_factor, *y_factor, *smear].map(f64::to_bits)),
            Def::Spline(spline) => Ir::Spline(self.inline_spline(spline)),
        };
        let id = self.intern(ir);
        self.inlined.insert(def, id);
        id
    }

    fn resolve(&self, coordinate: GradientCoordinate) -> i32 {
        match coordinate {
            GradientCoordinate::Absolute(coordinate) => coordinate,
            GradientCoordinate::Anchor(anchor) => self.anchors.resolve(anchor),
        }
    }

    fn inline_spline(&mut self, spline: &SplineDef) -> SplineIr {
        match spline {
            SplineDef::Constant(value) => SplineIr::Constant(value.to_bits()),
            SplineDef::Multipoint { coordinate, points } => SplineIr::Multipoint {
                coordinate: self.inline(*coordinate),
                points: points
                    .iter()
                    .map(|point| SplinePointIr {
                        location: point.location.to_bits(),
                        value: self.inline_spline(&point.value),
                        derivative: point.derivative.to_bits(),
                    })
                    .collect(),
            },
        }
    }

    fn reuse_or_prepare(&mut self, input: DefId) -> IrId {
        let id = match self.cache_keys.get(&input) {
            Some(&id) => id,
            None => {
                let id = self.prepare(input);
                self.cache_keys.insert(input, id);
                id
            }
        };
        self.intern(Ir::Cache(id))
    }

    fn prepare(&mut self, input: DefId) -> u32 {
        let id = u32::try_from(self.prepared.len()).expect("fewer than 2^32 caches");
        self.prepared.push(Prepared {
            input: IrId::MAX,
            range: Interval::NAI,
            axes: 0,
        });
        let input = self.optimize(input);
        self.prepared[id as usize] = Prepared {
            input,
            range: self.arena.range(input),
            axes: self.arena.axes(input),
        };
        id
    }

    pub(super) fn slice(&mut self, id: IrId, parent_axes: u8) -> IrId {
        if let Some(&sliced) = self.sliced.get(&(id, parent_axes)) {
            return sliced;
        }
        let ir = self.arena.get(id).clone();
        let sliced = match ir {
            Ir::Constant(_) => id,
            ir => {
                let axes = self.arena.axes(id);
                let rewritten = ir.map_children(|child| self.slice(child, axes));
                let rewritten = self.intern(rewritten);
                self.remove_axes(rewritten, parent_axes & !axes)
            }
        };
        self.sliced.insert((id, parent_axes), sliced);
        sliced
    }

    fn remove_axes(&mut self, mut id: IrId, axes: u8) -> IrId {
        let filtered = axes & !self.removed_axes(id) & ALL_AXES;
        for axis in [Axis::X, Axis::Z, Axis::Y] {
            if filtered & axis.bit() != 0 {
                id = self.intern(Ir::Slice {
                    axis,
                    coordinate: 0,
                    input: id,
                });
            }
        }
        id
    }

    fn removed_axes(&self, mut id: IrId) -> u8 {
        let mut axes = 0;
        while let Ir::Slice { axis, input, .. } = self.arena.get(id) {
            axes |= axis.bit();
            id = *input;
        }
        axes
    }
}
