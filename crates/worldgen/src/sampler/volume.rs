use crate::context::SamplerContext;
use crate::definition::Axis;
use calcite_math::java_clamp;
use crate::noise::VolumePoints;
use crate::sampler::islands::island_density;
use crate::sampler::point::{leaky_relu, spaghetti_rarity, squeeze};
use crate::sampler::{Node, NodeId, Program};
use crate::volume::Volume;

impl Program {
    pub fn sample_volume(&self, ctx: &mut SamplerContext, id: NodeId, out: &mut [f32], volume: &Volume) {
        if self.exact {
            self.sample_exact_volume(id, out, volume);
            return;
        }
        self.sample_wanted(ctx, id, out, volume, None);
    }

    pub(crate) fn sample_wanted(
        &self,
        ctx: &mut SamplerContext,
        id: NodeId,
        out: &mut [f32],
        volume: &Volume,
        mask: Option<&[bool]>,
    ) {
        if let Some(mask) = mask
            && self.pure(id)
            && !mask.contains(&true)
        {
            return;
        }
        match &self.nodes[id as usize] {
            Node::Constant(value) => out.fill(*value),
            Node::Noise {
                noise,
                xz_scale,
                y_scale,
            } => {
                out.fill(0.0);
                let points = VolumePoints { volume, mask };
                self.noises[*noise as usize].add_to_volume(out, &points, [*xz_scale, *y_scale], 1.0, &mut ctx.noise_scratch);
            }
            Node::ShiftedXz {
                shift_x,
                shift_z,
                noise,
                xz_scale,
                y_scale,
            } => {
                self.sample_volume(ctx, *shift_x, out, volume);
                let mut shift_z_values = ctx.take(volume.len());
                self.sample_volume(ctx, *shift_z, &mut shift_z_values, volume);
                let noise = &self.noises[*noise as usize];
                let mut index = 0;
                for x in 0..volume.size_x {
                    let base_x = f64::from(volume.block_x(x)) * xz_scale;
                    for z in 0..volume.size_z {
                        let base_z = f64::from(volume.block_z(z)) * xz_scale;
                        for y in 0..volume.size_y {
                            let noise_x = base_x + f64::from(out[index]);
                            let noise_y = f64::from(volume.block_y(y)) * y_scale;
                            let noise_z = base_z + f64::from(shift_z_values[index]);
                            out[index] = noise.get(noise_x, noise_y, noise_z);
                            index += 1;
                        }
                    }
                }
                ctx.give(shift_z_values);
            }
            Node::ShiftedXyz {
                shift,
                noise,
                xz_scale,
                y_scale,
            } => {
                self.sample_volume(ctx, shift[0], out, volume);
                let mut shift_y_values = ctx.take(volume.len());
                self.sample_volume(ctx, shift[1], &mut shift_y_values, volume);
                let mut shift_z_values = ctx.take(volume.len());
                self.sample_volume(ctx, shift[2], &mut shift_z_values, volume);
                let noise = &self.noises[*noise as usize];
                let mut index = 0;
                for x in 0..volume.size_x {
                    let base_x = f64::from(volume.block_x(x)) * xz_scale;
                    for z in 0..volume.size_z {
                        let base_z = f64::from(volume.block_z(z)) * xz_scale;
                        for y in 0..volume.size_y {
                            let noise_x = base_x + f64::from(out[index]);
                            let noise_y = f64::from(volume.block_y(y)) * y_scale
                                + f64::from(shift_y_values[index]);
                            let noise_z = base_z + f64::from(shift_z_values[index]);
                            out[index] = noise.get(noise_x, noise_y, noise_z);
                            index += 1;
                        }
                    }
                }
                ctx.give(shift_z_values);
                ctx.give(shift_y_values);
            }
            Node::ShiftB(noise) => {
                let transposed = Volume {
                    size_x: volume.size_z,
                    size_y: volume.size_x,
                    size_z: 1,
                    min_x: volume.min_z,
                    min_y: volume.min_x,
                    min_z: 0,
                    step_x: volume.step_z,
                    step_y: volume.step_x,
                    step_z: 1,
                };
                let mut values = ctx.take(transposed.len());
                values.fill(0.0);
                let points = VolumePoints {
                    volume: &transposed,
                    mask: None,
                };
                self.noises[*noise as usize].add_to_volume(&mut values, &points, [0.25, 0.25], 4.0, &mut ctx.noise_scratch);
                for z in 0..volume.size_z {
                    for x in 0..volume.size_x {
                        let value = values[transposed.index(z, x, 0)];
                        fill_column(out, volume, x, z, value);
                    }
                }
                ctx.give(values);
            }
            Node::EndIslands { full } => {
                for z in 0..volume.size_z {
                    let block_z = volume.block_z(z);
                    for x in 0..volume.size_x {
                        let value = island_density(self.islands(), volume.block_x(x), block_z, *full);
                        fill_column(out, volume, x, z, value);
                    }
                }
            }
            Node::Interpolated {
                input,
                cell_width,
                cell_height,
            } => {
                // 1.21.1 NoiseInterpolator during a chunk fill: trilinear interpolation
                // (updateForY/X/Z nesting) of the input sampled at cell corners.
                let (cw, ch) = (*cell_width, *cell_height);
                let align = |v: i32, cell: i32| v.div_euclid(cell) * cell;
                let (min_cx, min_cy, min_cz) = (
                    align(volume.block_x(0), cw),
                    align(volume.block_y(0), ch),
                    align(volume.block_z(0), cw),
                );
                let corners = Volume::stepped(
                    [
                        (align(volume.block_x(volume.size_x - 1), cw) - min_cx) / cw + 2,
                        (align(volume.block_y(volume.size_y - 1), ch) - min_cy) / ch + 2,
                        (align(volume.block_z(volume.size_z - 1), cw) - min_cz) / cw + 2,
                    ],
                    [min_cx, min_cy, min_cz],
                    [cw, ch, cw],
                );
                let mut values = ctx.take(corners.len());
                self.sample_volume(ctx, *input, &mut values, &corners);
                let lerp = |t: f64, a: f64, b: f64| a + t * (b - a);
                let mut index = 0;
                for x in 0..volume.size_x {
                    let block_x = volume.block_x(x);
                    let base_x = align(block_x, cw);
                    let fx = (block_x - base_x) as f64 / cw as f64;
                    let ix = ((base_x - min_cx) / cw) as usize;
                    for z in 0..volume.size_z {
                        let block_z = volume.block_z(z);
                        let base_z = align(block_z, cw);
                        let fz = (block_z - base_z) as f64 / cw as f64;
                        let iz = ((base_z - min_cz) / cw) as usize;
                        for y in 0..volume.size_y {
                            let block_y = volume.block_y(y);
                            let base_y = align(block_y, ch);
                            let fy = (block_y - base_y) as f64 / ch as f64;
                            let iy = ((base_y - min_cy) / ch) as usize;
                            let v000 = values[corners.index(ix as i32, iy as i32, iz as i32)];
                            let v100 = values[corners.index(ix as i32 + 1, iy as i32, iz as i32)];
                            let v010 = values[corners.index(ix as i32, iy as i32 + 1, iz as i32)];
                            let v110 = values[corners.index(ix as i32 + 1, iy as i32 + 1, iz as i32)];
                            let v001 = values[corners.index(ix as i32, iy as i32, iz as i32 + 1)];
                            let v101 = values[corners.index(ix as i32 + 1, iy as i32, iz as i32 + 1)];
                            let v011 = values[corners.index(ix as i32, iy as i32 + 1, iz as i32 + 1)];
                            let v111 = values[corners.index(ix as i32 + 1, iy as i32 + 1, iz as i32 + 1)];
                            let xz00 = lerp(fy, v000.into(), v010.into());
                            let xz10 = lerp(fy, v100.into(), v110.into());
                            let xz01 = lerp(fy, v001.into(), v011.into());
                            let xz11 = lerp(fy, v101.into(), v111.into());
                            let z0 = lerp(fx, xz00, xz10);
                            let z1 = lerp(fx, xz01, xz11);
                            out[index] = lerp(fz, z0, z1) as f32;
                            index += 1;
                        }
                    }
                }
                ctx.give(values);
            }
            Node::WeirdScaledSampler { input, noise, mapper } => {
                self.sample_volume(ctx, *input, out, volume);
                let noise = &self.noises[*noise as usize];
                let mut index = 0;
                for x in 0..volume.size_x {
                    let block_x = volume.block_x(x);
                    for z in 0..volume.size_z {
                        let block_z = volume.block_z(z);
                        for y in 0..volume.size_y {
                            let rarity = spaghetti_rarity(*mapper, f64::from(out[index]));
                            let value = noise.get(f64::from(block_x) / rarity, f64::from(volume.block_y(y)) / rarity, f64::from(block_z) / rarity);
                            out[index] = (rarity * f64::from(value.abs())) as f32;
                            index += 1;
                        }
                    }
                }
            }
            Node::FlatCache(input) => {
                // 1.21.1 FlatCache: the input sampled once per quart column at y=0.
                let (min_qx, min_qz) = (volume.block_x(0) >> 2, volume.block_z(0) >> 2);
                let (max_qx, max_qz) = (volume.block_x(volume.size_x - 1) >> 2, volume.block_z(volume.size_z - 1) >> 2);
                let quarts = Volume::stepped([max_qx - min_qx + 1, 1, max_qz - min_qz + 1], [min_qx << 2, 0, min_qz << 2], [4, 1, 4]);
                let mut values = ctx.take(quarts.len());
                self.sample_volume(ctx, *input, &mut values, &quarts);
                let mut index = 0;
                for x in 0..volume.size_x {
                    let qx = (volume.block_x(x) >> 2) - min_qx;
                    for z in 0..volume.size_z {
                        let qz = (volume.block_z(z) >> 2) - min_qz;
                        let value = values[quarts.index(qx, 0, qz)];
                        for _ in 0..volume.size_y {
                            out[index] = value;
                            index += 1;
                        }
                    }
                }
                ctx.give(values);
            }
            Node::Distance(..) => self.naive_volume(ctx, id, out, volume),
            Node::Gradient(gradient) => gradient_volume(out, volume, gradient.axis, |coordinate| gradient.compute(coordinate)),
            Node::Map(input, op) => self.map_volume(ctx, *input, out, (volume, mask), |value| op.apply(value)),
            Node::External(field, fallback) => match ctx.field(*field) {
                Some(sampler) => sampler.sample_volume(out, volume),
                None => out.fill(*fallback),
            },
            Node::Abs(input) => self.map_volume(ctx, *input, out, (volume, mask), f32::abs),
            Node::Square(input) => self.map_volume(ctx, *input, out, (volume, mask), |value| value * value),
            Node::Cube(input) => self.map_volume(ctx, *input, out, (volume, mask), |value| value * value * value),
            Node::LeakyRelu(input, factor) => {
                self.map_volume(ctx, *input, out, (volume, mask), |value| leaky_relu(value, *factor))
            }
            Node::Negate(input) => self.map_volume(ctx, *input, out, (volume, mask), |value| -value),
            Node::Squeeze(input) => self.map_volume(ctx, *input, out, (volume, mask), squeeze),
            Node::ConstAdd(input, constant) => {
                self.map_volume(ctx, *input, out, (volume, mask), |value| value + constant)
            }
            Node::ConstSub(constant, input) => {
                self.map_volume(ctx, *input, out, (volume, mask), |value| constant - value)
            }
            Node::ConstMul(input, constant) => {
                self.map_volume(ctx, *input, out, (volume, mask), |value| value * constant)
            }
            Node::ConstDiv(constant, input) => {
                self.map_volume(ctx, *input, out, (volume, mask), |value| constant / value)
            }
            Node::ConstMin(input, constant) => self.map_volume(ctx, *input, out, (volume, mask), |value| {
                if *constant < value { *constant } else { value }
            }),
            Node::ConstMax(input, constant) => self.map_volume(ctx, *input, out, (volume, mask), |value| {
                if *constant > value { *constant } else { value }
            }),
            Node::Clamp(input, low, high) => {
                self.map_volume(ctx, *input, out, (volume, mask), |value| java_clamp(value, *low, *high))
            }
            Node::RangeChoiceConst {
                input,
                min,
                max,
                in_range,
                out_of_range,
            } => self.map_volume(ctx, *input, out, (volume, mask), |value| {
                if value >= *min && value < *max {
                    *in_range
                } else {
                    *out_of_range
                }
            }),
            Node::Cache { id, input } => {
                if !ctx.caches_enabled() {
                    return self.sample_volume(ctx, *input, out, volume);
                }
                if !ctx.holds_volume(*id, volume) {
                    let mut values = ctx.begin_volume(*id, volume);
                    self.sample_volume(ctx, *input, &mut values, volume);
                    ctx.finish_volume(*id, values);
                }
                ctx.copy_volume(*id, out);
            }
            Node::BlendDensity(input) => {
                self.sample_volume(ctx, *input, out, volume);
                if let Some(blender) = ctx.blender() {
                    let mut index = 0;
                    for x in 0..volume.size_x {
                        let block_x = volume.block_x(x);
                        for z in 0..volume.size_z {
                            let block_z = volume.block_z(z);
                            for y in 0..volume.size_y {
                                out[index] =
                                    blender.blend_density(block_x, volume.block_y(y), block_z, out[index]);
                                index += 1;
                            }
                        }
                    }
                }
            }
            Node::Upscale { input, upscaler } => self.upscaled_volume(ctx, *input, upscaler, out, volume),
            Node::UpscaleNearest { input, cells } => self.nearest_volume(ctx, *input, *cells, out, volume),
            Node::WarpConst { input, offset } => self.warp_const_volume(ctx, *input, *offset, out, volume),
            Node::WarpXz { input, offset_x, offset_z } => self.warped_xz_volume(ctx, [*input, *offset_x, *offset_z], out, volume),
            Node::Warp { input, offsets } => self.warped_volume(ctx, *input, *offsets, out, volume),
            Node::SliceX(input, slice) => self.slice_x(ctx, *input, *slice, out, volume),
            Node::SliceY(input, slice) => self.slice_y(ctx, *input, *slice, out, volume),
            Node::SliceZ(input, slice) => self.slice_z(ctx, *input, *slice, out, volume),
            Node::SliceXz(input, slice_x, slice_z) => {
                self.slice_xz(ctx, *input, [*slice_x, *slice_z], out, volume)
            }
            Node::FindTopSurface {
                density,
                upper_bound,
                lower_bound,
                cell_height,
            } => {
                assert!(volume.size_y == 1, "Cannot sample with sizeY={}", volume.size_y);
                self.sample_volume(ctx, *upper_bound, out, volume);
                let mut index = 0;
                for x in 0..volume.size_x {
                    let block_x = volume.block_x(x);
                    for z in 0..volume.size_z {
                        let upper = out[index];
                        let surface = self.find_surface(
                            ctx,
                            *density,
                            *lower_bound,
                            *cell_height,
                            block_x,
                            volume.block_z(z),
                            upper,
                        );
                        out[index] = surface as f32;
                        index += 1;
                    }
                }
            }
            Node::Spline(spline) => self.spline_volume(ctx, *spline, out, volume),
            Node::Add(..)
            | Node::Zip(..)
            | Node::Sub(..)
            | Node::Mul(..)
            | Node::Div(..)
            | Node::Min(..)
            | Node::Max(..)
            | Node::Lerp(..)
            | Node::LerpConstFirst(..)
            | Node::LerpConstSecond(..)
            | Node::RangeChoice { .. }
            | Node::IntervalSelect { .. }
            | Node::IntervalSelectSingle { .. } => self.combine_volume(ctx, id, out, volume, mask),
        }
    }

    fn map_volume(
        &self,
        ctx: &mut SamplerContext,
        input: NodeId,
        out: &mut [f32],
        (volume, mask): (&Volume, Option<&[bool]>),
        op: impl Fn(f32) -> f32,
    ) {
        self.sample_wanted(ctx, input, out, volume, mask);
        for value in out.iter_mut() {
            *value = op(*value);
        }
    }

    fn naive_volume(&self, ctx: &mut SamplerContext, id: NodeId, out: &mut [f32], volume: &Volume) {
        let mut index = 0;
        for x in 0..volume.size_x {
            let block_x = volume.block_x(x);
            for z in 0..volume.size_z {
                let block_z = volume.block_z(z);
                for y in 0..volume.size_y {
                    out[index] = self.sample(ctx, id, block_x, volume.block_y(y), block_z);
                    index += 1;
                }
            }
        }
    }
}

pub(crate) fn fill_column(out: &mut [f32], volume: &Volume, x: i32, z: i32, value: f32) {
    let start = volume.index(x, 0, z);
    out[start..start + volume.size_y as usize].fill(value);
}

fn gradient_volume(out: &mut [f32], volume: &Volume, axis: Axis, compute: impl Fn(i32) -> f32) {
    match axis {
        Axis::X => {
            for x in 0..volume.size_x {
                let value = compute(volume.block_x(x));
                for z in 0..volume.size_z {
                    fill_column(out, volume, x, z, value);
                }
            }
        }
        Axis::Y => {
            for y in 0..volume.size_y {
                let value = compute(volume.block_y(y));
                for z in 0..volume.size_z {
                    for x in 0..volume.size_x {
                        out[volume.index(x, y, z)] = value;
                    }
                }
            }
        }
        Axis::Z => {
            for z in 0..volume.size_z {
                let value = compute(volume.block_z(z));
                for x in 0..volume.size_x {
                    fill_column(out, volume, x, z, value);
                }
            }
        }
    }
}
