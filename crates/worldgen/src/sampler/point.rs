use crate::context::SamplerContext;
use crate::mth::{floor_f32, lerp};
use calcite_math::{java_clamp, java_max, java_min};
use crate::sampler::islands::island_density;
use crate::sampler::ops::distance;
use crate::sampler::{Node, NodeId, Program};

/// 1.21.1 NoiseRouterData.QuantizedSpaghettiRarity step functions.
pub(crate) fn spaghetti_rarity(mapper: u8, value: f64) -> f64 {
    if mapper == 2 {
        if value < -0.75 {
            0.5
        } else if value < -0.5 {
            0.75
        } else if value < 0.5 {
            1.0
        } else if value < 0.75 {
            2.0
        } else {
            3.0
        }
    } else if value < -0.5 {
        0.75
    } else if value < 0.0 {
        1.0
    } else if value < 0.5 {
        1.5
    } else {
        2.0
    }
}

impl Program {
    pub fn sample(&self, ctx: &mut SamplerContext, id: NodeId, x: i32, y: i32, z: i32) -> f32 {
        if self.exact {
            return self.sample_exact(id, x, y, z) as f32;
        }
        match &self.nodes[id as usize] {
            Node::Constant(value) => *value,
            Node::Noise {
                noise,
                xz_scale,
                y_scale,
            } => self.noises[*noise as usize].get(
                f64::from(x) * xz_scale,
                f64::from(y) * y_scale,
                f64::from(z) * xz_scale,
            ),
            Node::ShiftedXz {
                shift_x,
                shift_z,
                noise,
                xz_scale,
                y_scale,
            } => {
                let noise_x = f64::from(x) * xz_scale + f64::from(self.sample(ctx, *shift_x, x, y, z));
                let noise_y = f64::from(y) * y_scale;
                let noise_z = f64::from(z) * xz_scale + f64::from(self.sample(ctx, *shift_z, x, y, z));
                self.noises[*noise as usize].get(noise_x, noise_y, noise_z)
            }
            Node::ShiftedXyz {
                shift,
                noise,
                xz_scale,
                y_scale,
            } => {
                let noise_x = f64::from(x) * xz_scale + f64::from(self.sample(ctx, shift[0], x, y, z));
                let noise_y = f64::from(y) * y_scale + f64::from(self.sample(ctx, shift[1], x, y, z));
                let noise_z = f64::from(z) * xz_scale + f64::from(self.sample(ctx, shift[2], x, y, z));
                self.noises[*noise as usize].get(noise_x, noise_y, noise_z)
            }
            Node::ShiftB(noise) => {
                self.noises[*noise as usize].get(f64::from(z) * 0.25, f64::from(x) * 0.25, 0.0) * 4.0
            }
            Node::EndIslands { full } => island_density(self.islands(), x, z, *full),
            // 1.21.1's interpolator inside a chunk fill (the context material rules and
            // aquifer sampling run in): trilinear interpolation of the input at cell
            // corners, Java's updateForY/X/Z nesting. (Outside a fill Java delegates to
            // the input; the paths that sample that way here — surface scans at cell
            // corners — get fraction 0 and the same values either way.)
            Node::Interpolated { input, cell_width, cell_height } => {
                let (cw, ch) = (*cell_width, *cell_height);
                let (bx, by, bz) = (x.div_euclid(cw) * cw, y.div_euclid(ch) * ch, z.div_euclid(cw) * cw);
                let mut corner = |dx: i32, dy: i32, dz: i32| f64::from(self.sample(ctx, *input, bx + dx * cw, by + dy * ch, bz + dz * cw));
                let lerp = |t: f64, a: f64, b: f64| a + t * (b - a);
                let (fx, fy, fz) = ((x - bx) as f64 / cw as f64, (y - by) as f64 / ch as f64, (z - bz) as f64 / cw as f64);
                let xz00 = lerp(fy, corner(0, 0, 0), corner(0, 1, 0));
                let xz10 = lerp(fy, corner(1, 0, 0), corner(1, 1, 0));
                let xz01 = lerp(fy, corner(0, 0, 1), corner(0, 1, 1));
                let xz11 = lerp(fy, corner(1, 0, 1), corner(1, 1, 1));
                lerp(fz, lerp(fx, xz00, xz10), lerp(fx, xz01, xz11)) as f32
            }
            Node::FlatCache(input) => self.sample(ctx, *input, (x >> 2) << 2, 0, (z >> 2) << 2),
            Node::WeirdScaledSampler { input, noise, mapper } => {
                let rarity = spaghetti_rarity(*mapper, f64::from(self.sample(ctx, *input, x, y, z)));
                (rarity * self.noises[*noise as usize].get(f64::from(x) / rarity, f64::from(y) / rarity, f64::from(z) / rarity).abs() as f64) as f32
            }
            Node::Distance([px, py, pz], metric) => {
                distance(*metric, [px.wrapping_sub(x) as f32, py.wrapping_sub(y) as f32, pz.wrapping_sub(z) as f32])
            }
            Node::Gradient(gradient) => gradient.compute(gradient.axis.choose(x, y, z)),
            Node::Map(input, op) => op.apply(self.sample(ctx, *input, x, y, z)),
            Node::Zip(left, right, op) => {
                let left = self.sample(ctx, *left, x, y, z);
                op.apply(left, self.sample(ctx, *right, x, y, z))
            }
            Node::External(field, fallback) => match ctx.field(*field) {
                Some(sampler) => sampler.sample(x, y, z),
                None => *fallback,
            },
            Node::Abs(input) => self.sample(ctx, *input, x, y, z).abs(),
            Node::Square(input) => {
                let value = self.sample(ctx, *input, x, y, z);
                value * value
            }
            Node::Cube(input) => {
                let value = self.sample(ctx, *input, x, y, z);
                value * value * value
            }
            Node::LeakyRelu(input, factor) => leaky_relu(self.sample(ctx, *input, x, y, z), *factor),
            Node::Negate(input) => -self.sample(ctx, *input, x, y, z),
            Node::Squeeze(input) => squeeze(self.sample(ctx, *input, x, y, z)),
            Node::Add(left, right) => {
                self.sample(ctx, *left, x, y, z) + self.sample(ctx, *right, x, y, z)
            }
            Node::ConstAdd(input, value) => self.sample(ctx, *input, x, y, z) + value,
            Node::Sub(left, right) => {
                self.sample(ctx, *left, x, y, z) - self.sample(ctx, *right, x, y, z)
            }
            Node::ConstSub(value, input) => value - self.sample(ctx, *input, x, y, z),
            Node::Mul(left, right) => {
                let left = self.sample(ctx, *left, x, y, z);
                if left == 0.0 {
                    0.0
                } else {
                    left * self.sample(ctx, *right, x, y, z)
                }
            }
            Node::ConstMul(input, value) => self.sample(ctx, *input, x, y, z) * value,
            Node::Div(left, right) => {
                let left = self.sample(ctx, *left, x, y, z);
                if left == 0.0 {
                    0.0
                } else {
                    left / self.sample(ctx, *right, x, y, z)
                }
            }
            Node::ConstDiv(value, input) => value / self.sample(ctx, *input, x, y, z),
            Node::Min(left, right, right_min) => {
                let left = self.sample(ctx, *left, x, y, z);
                if left <= *right_min {
                    left
                } else {
                    java_min(left, self.sample(ctx, *right, x, y, z))
                }
            }
            Node::ConstMin(input, value) => java_min(self.sample(ctx, *input, x, y, z), *value),
            Node::Max(left, right, right_max) => {
                let left = self.sample(ctx, *left, x, y, z);
                if left >= *right_max {
                    left
                } else {
                    java_max(left, self.sample(ctx, *right, x, y, z))
                }
            }
            Node::ConstMax(input, value) => java_max(self.sample(ctx, *input, x, y, z), *value),
            Node::Clamp(input, low, high) => java_clamp(self.sample(ctx, *input, x, y, z), *low, *high),
            Node::Lerp(alpha, first, second) => {
                let alpha = self.sample(ctx, *alpha, x, y, z);
                if alpha == 0.0 {
                    self.sample(ctx, *first, x, y, z)
                } else if alpha == 1.0 {
                    self.sample(ctx, *second, x, y, z)
                } else {
                    let first = self.sample(ctx, *first, x, y, z);
                    lerp(alpha, first, self.sample(ctx, *second, x, y, z))
                }
            }
            Node::LerpConstFirst(alpha, first, second) => {
                let alpha = self.sample(ctx, *alpha, x, y, z);
                if alpha == 0.0 {
                    *first
                } else if alpha == 1.0 {
                    self.sample(ctx, *second, x, y, z)
                } else {
                    lerp(alpha, *first, self.sample(ctx, *second, x, y, z))
                }
            }
            Node::LerpConstSecond(alpha, first, second) => {
                let alpha = self.sample(ctx, *alpha, x, y, z);
                if alpha == 0.0 {
                    self.sample(ctx, *first, x, y, z)
                } else if alpha == 1.0 {
                    *second
                } else {
                    lerp(alpha, self.sample(ctx, *first, x, y, z), *second)
                }
            }
            Node::RangeChoice {
                input,
                min,
                max,
                in_range,
                out_of_range,
            } => {
                let value = self.sample(ctx, *input, x, y, z);
                let chosen = if value >= *min && value < *max {
                    in_range
                } else {
                    out_of_range
                };
                self.sample(ctx, *chosen, x, y, z)
            }
            Node::RangeChoiceConst {
                input,
                min,
                max,
                in_range,
                out_of_range,
            } => {
                let value = self.sample(ctx, *input, x, y, z);
                if value >= *min && value < *max {
                    *in_range
                } else {
                    *out_of_range
                }
            }
            Node::IntervalSelect {
                input,
                thresholds,
                functions,
            } => {
                let value = self.sample(ctx, *input, x, y, z);
                self.sample(ctx, functions[select(thresholds, value)], x, y, z)
            }
            Node::IntervalSelectSingle {
                input,
                threshold,
                below,
                above,
            } => {
                let value = self.sample(ctx, *input, x, y, z);
                let chosen = if value < *threshold { below } else { above };
                self.sample(ctx, *chosen, x, y, z)
            }
            Node::Cache { id, input } => {
                if !ctx.caches_enabled() {
                    return self.sample(ctx, *input, x, y, z);
                }
                if let Some(value) = ctx.cached_value(*id, x, y, z) {
                    return value;
                }
                let value = self.sample(ctx, *input, x, y, z);
                ctx.store_value(*id, x, y, z, value);
                value
            }
            Node::BlendDensity(input) => {
                let value = self.sample(ctx, *input, x, y, z);
                match ctx.blender() {
                    Some(blender) => blender.blend_density(x, y, z, value),
                    None => value,
                }
            }
            Node::Upscale { input, upscaler } => self.sample_upscaled(ctx, *input, upscaler, [x, y, z]),
            Node::UpscaleNearest { input, cells } => self.sample_nearest(ctx, *input, *cells, [x, y, z]),
            Node::WarpConst { input, offset } => {
                self.sample(ctx, *input, x.wrapping_add(offset[0]), y.wrapping_add(offset[1]), z.wrapping_add(offset[2]))
            }
            Node::WarpXz { input, offset_x, offset_z } => self.sample_warped_xz(ctx, [*input, *offset_x, *offset_z], [x, y, z]),
            Node::Warp { input, offsets } => self.sample_warped(ctx, *input, *offsets, [x, y, z]),
            Node::SliceX(input, slice) => self.sample(ctx, *input, *slice, y, z),
            Node::SliceY(input, slice) => self.sample(ctx, *input, x, *slice, z),
            Node::SliceZ(input, slice) => self.sample(ctx, *input, x, y, *slice),
            Node::SliceXz(input, slice_x, slice_z) => self.sample(ctx, *input, *slice_x, y, *slice_z),
            Node::FindTopSurface {
                density,
                upper_bound,
                lower_bound,
                cell_height,
            } => {
                let upper = self.sample(ctx, *upper_bound, x, y, z);
                self.find_surface(ctx, *density, *lower_bound, *cell_height, x, z, upper) as f32
            }
            Node::Spline(spline) => self.sample_spline(ctx, *spline, x, y, z),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find_surface(
        &self,
        ctx: &mut SamplerContext,
        density: NodeId,
        lower_bound: i32,
        cell_height: i32,
        x: i32,
        z: i32,
        upper: f32,
    ) -> i32 {
        let top = floor_f32(upper / cell_height as f32).wrapping_mul(cell_height);
        if top <= lower_bound {
            return lower_bound;
        }
        let mut probe = top;
        while probe >= lower_bound {
            if self.sample(ctx, density, x, probe, z) > 0.0 {
                return probe;
            }
            probe = probe.wrapping_sub(cell_height);
        }
        lower_bound
    }
}

pub(crate) fn leaky_relu(value: f32, factor: f32) -> f32 {
    if value > 0.0 { value } else { value * factor }
}

pub(crate) fn squeeze(value: f32) -> f32 {
    let clamped = java_clamp(value, -1.0, 1.0);
    clamped / 2.0 - clamped * clamped * clamped / 24.0
}

pub(crate) fn select(thresholds: &[f32], value: f32) -> usize {
    thresholds
        .iter()
        .position(|threshold| value < *threshold)
        .unwrap_or(thresholds.len())
}
