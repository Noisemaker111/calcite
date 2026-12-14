use crate::compile::Compiler;
use crate::compile::ir::{Facts, Ir, IrId, SplineIr, for_each_coordinate};
use crate::definition::{Binary, noises, Unary};
use crate::sampler::round;
use crate::interval::Interval;
use calcite_math::{java_max, java_min};
use crate::noise::{BlendedNoise, NormalNoise};
use crate::sampler::{leaky_relu, modify_range, squeeze};

impl Compiler<'_> {
    pub(super) fn intern(&mut self, ir: Ir) -> IrId {
        if let Some(id) = self.arena.find(&ir) {
            return id;
        }
        let facts = Facts {
            range: self.range_of(&ir),
            axes: self.axes_of(&ir),
        };
        self.arena.insert(ir, facts)
    }

    fn range_of(&self, ir: &Ir) -> Interval {
        let range = |id: IrId| self.arena.range(id);
        match ir {
            Ir::Constant(value) => Interval::exact(f32::from_bits(*value)),
            Ir::Noise { noise, .. } => noise_range(*noise),
            Ir::WeirdScaledSampler { noise, mapper, .. } => {
                let max_rarity = if *mapper == 2 { 3.0 } else { 2.0 };
                Interval::of(0.0, max_rarity * noise_range(*noise).max)
            }
            Ir::ShiftA(noise) | Ir::ShiftB(noise) | Ir::Shift(noise) => {
                noise_range(*noise) * Interval::exact(4.0)
            }
            Ir::EndIslands | Ir::EndIslandsFull => Interval::of(-0.84375, 0.5625),
            Ir::Distance(..) => Interval::of(0.0, f32::INFINITY),
            Ir::Gradient {
                from_value,
                to_value,
                ..
            } => Interval::encapsulating_values(f32::from_bits(*from_value), f32::from_bits(*to_value)),
            Ir::BlendAlpha => Interval::of(0.0, 1.0),
            Ir::BlendOffset | Ir::Beardifier => Interval::INFINITE,
            Ir::Unary(unary, input) => {
                let input = range(*input);
                match unary {
                    Unary::Abs => Interval::abs(input),
                    Unary::Square => Interval::square(input),
                    Unary::Cube => Interval::map_monotonic(input, |value| value * value * value),
                    Unary::HalfNegative => Interval::map_monotonic(input, |value| leaky_relu(value, 0.5)),
                    Unary::QuarterNegative => {
                        Interval::map_monotonic(input, |value| leaky_relu(value, 0.25))
                    }
                    Unary::Negate => Interval::exact(0.0) - input,
                    Unary::Squeeze => Interval::map_monotonic(input, squeeze),
                    Unary::Sqrt => Interval::pow(input, Interval::exact(0.5)),
                    Unary::Reciprocal => Interval::reciprocal(input),
                    Unary::Log => Interval::log(input),
                    Unary::Sign => Interval::sign(input),
                }
            }
            Ir::Round { rounding, input, multiple } => {
                let multiple = range(*multiple);
                Interval::map_monotonic(range(*input) / multiple, |value| round(*rounding, value)) * multiple
            }
            Ir::Pow(base, exponent) => Interval::pow(range(*base), range(*exponent)),
            Ir::Binary(binary, left, right) => {
                let (left, right) = (range(*left), range(*right));
                match binary {
                    Binary::Add => left + right,
                    Binary::Sub => left - right,
                    Binary::Mul => left * right,
                    Binary::Div => left / right,
                    Binary::Min => Interval::min(left, right),
                    Binary::Max => Interval::max(left, right),
                }
            }
            Ir::Clamp { input, min, max } => {
                Interval::clamp(range(*input), f32::from_bits(*min), f32::from_bits(*max))
            }
            Ir::Lerp([alpha, first, second]) => Interval::lerp(range(*alpha), range(*first), range(*second)),
            Ir::RangeChoice {
                in_range,
                out_of_range,
                ..
            } => Interval::encapsulating([range(*in_range), range(*out_of_range)]),
            Ir::IntervalSelect { functions, .. } => {
                Interval::encapsulating(functions.iter().map(|function| range(*function)))
            }
            Ir::BlendDensity(input)
            | Ir::Interpolated(input)
            | Ir::FlatCache(input)
            | Ir::DomainWarp { input, .. }
            | Ir::Slice { input, .. } => range(*input),
            Ir::Upscale { input, axes: [x, y, z] } => {
                let range = modify_range(range(*input), *z);
                let range = modify_range(range, *x);
                modify_range(range, *y)
            }
            Ir::FindTopSurface {
                upper_bound,
                lower_bound,
                ..
            } => {
                let lower = *lower_bound as f32;
                Interval::of(lower, java_max(lower, range(*upper_bound).max))
            }
            Ir::OldBlendedNoise(scales) => {
                let [xz_scale, y_scale, xz_factor, y_factor, smear] = scales.map(f64::from_bits);
                BlendedNoise {
                    xz_scale,
                    y_scale,
                    xz_factor,
                    y_factor,
                    smear,
                }
                .range()
            }
            Ir::Spline(spline) => self.spline_range(spline),
            Ir::Cache(id) => self.prepared[*id as usize].range,
        }
    }

    fn axes_of(&self, ir: &Ir) -> u8 {
        let axes = |id: IrId| self.arena.axes(id);
        match ir {
            Ir::Constant(_) => 0,
            Ir::Noise {
                xz_scale,
                y_scale,
                shift,
                ..
            } => {
                let mut own = 7;
                if f64::from_bits(*y_scale) == 0.0 {
                    own &= !2;
                }
                if f64::from_bits(*xz_scale) == 0.0 {
                    own &= !5;
                }
                own | axes(shift[0]) | axes(shift[1]) | axes(shift[2])
            }
            Ir::ShiftA(_) | Ir::ShiftB(_) | Ir::EndIslands | Ir::EndIslandsFull | Ir::BlendAlpha | Ir::BlendOffset => 5,
            Ir::Shift(_) | Ir::Distance(..) | Ir::Beardifier | Ir::OldBlendedNoise(_) | Ir::WeirdScaledSampler { .. } => 7,
            Ir::Gradient { axis, .. } => axis.bit(),
            Ir::Unary(_, input)
            | Ir::Clamp { input, .. }
            | Ir::BlendDensity(input)
            | Ir::Interpolated(input)
            | Ir::Upscale { input, .. } => axes(*input),
            // FlatCache samples its input at y=0 only, so its value never depends on y.
            Ir::FlatCache(input) => axes(*input) & !2,
            Ir::DomainWarp { input, offsets } => offsets.iter().fold(axes(*input), |all, offset| all | axes(*offset)),
            Ir::Binary(_, left, right) | Ir::Pow(left, right) | Ir::Round { input: left, multiple: right, .. } => axes(*left) | axes(*right),
            Ir::Lerp(children) => children.iter().fold(0, |all, child| all | axes(*child)),
            Ir::RangeChoice {
                input,
                in_range,
                out_of_range,
                ..
            } => axes(*input) | axes(*in_range) | axes(*out_of_range),
            Ir::IntervalSelect { input, functions, .. } => {
                functions.iter().fold(axes(*input), |all, function| all | axes(*function))
            }
            Ir::Slice { axis, input, .. } => axes(*input) & !axis.bit(),
            Ir::FindTopSurface {
                density,
                upper_bound,
                ..
            } => (axes(*density) | axes(*upper_bound)) & !2,
            Ir::Spline(spline) => {
                let mut all = 0;
                for_each_coordinate(spline, &mut |coordinate| all |= axes(coordinate));
                all
            }
            Ir::Cache(id) => self.prepared[*id as usize].axes,
        }
    }

    fn spline_range(&self, spline: &SplineIr) -> Interval {
        let (coordinate, points) = match spline {
            SplineIr::Constant(value) => return Interval::exact(f32::from_bits(*value)),
            SplineIr::Multipoint { coordinate, points } => (*coordinate, points),
        };
        let location = |index: usize| f32::from_bits(points[index].location);
        let derivative = |index: usize| f32::from_bits(points[index].derivative);
        let extend = |input: f32, value: f32, index: usize| {
            if derivative(index) == 0.0 {
                value
            } else {
                value + derivative(index) * (input - location(index))
            }
        };
        let last = points.len() - 1;
        let mut low = f32::INFINITY;
        let mut high = f32::NEG_INFINITY;
        let input = self.arena.range(coordinate);
        if input.is_nai() {
            return input;
        }
        if input.min < location(0) {
            let first = self.spline_range(&points[0].value);
            let edge1 = extend(input.min, first.min, 0);
            let edge2 = extend(input.min, first.max, 0);
            low = java_min(low, java_min(edge1, edge2));
            high = java_max(high, java_max(edge1, edge2));
        }
        if input.max > location(last) {
            let end = self.spline_range(&points[last].value);
            let edge1 = extend(input.max, end.min, last);
            let edge2 = extend(input.max, end.max, last);
            low = java_min(low, java_min(edge1, edge2));
            high = java_max(high, java_max(edge1, edge2));
        }
        let values: Vec<Interval> = points.iter().map(|point| self.spline_range(&point.value)).collect();
        for value in &values {
            low = java_min(low, value.min);
            high = java_max(high, value.max);
        }
        for index in 0..last {
            let difference = location(index + 1) - location(index);
            let (first, second) = (values[index], values[index + 1]);
            let (d1, d2) = (derivative(index), derivative(index + 1));
            if d1 != 0.0 || d2 != 0.0 {
                let p1 = d1 * difference;
                let p2 = d2 * difference;
                let min_lerp1 = java_min(first.min, second.min);
                let max_lerp1 = java_max(first.max, second.max);
                let min_a = p1 - second.max + first.min;
                let max_a = p1 - second.min + first.max;
                let min_b = -p2 + second.min - first.max;
                let max_b = -p2 + second.max - first.min;
                let min_lerp2 = java_min(min_a, min_b);
                let max_lerp2 = java_max(max_a, max_b);
                low = java_min(low, min_lerp1 + 0.25 * min_lerp2);
                high = java_max(high, max_lerp1 + 0.25 * max_lerp2);
            }
        }
        Interval::of(low, high)
    }
}

fn noise_range(noise: u16) -> Interval {
    NormalNoise::new(&noises()[noise as usize]).range()
}
