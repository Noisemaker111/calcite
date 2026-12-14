// Exact-mode evaluation: the same Node graph as the f32 sampler, evaluated in f64
// with 1.21.1 Java's operation order (double density functions). Constants and noise
// octave amplitudes widen from their f32 storage; everything else is carried in f64
// from the leaves to the root, so only the final cast back to f32 can round.
// External fields (blend alpha/offset, beardifier) have no f64 context here and use
// their node's fallback, i.e. exact mode assumes no blender or beardifier.

use crate::definition::{Metric, Rounding, Tiling, UpscaleMode};
use crate::sampler::islands::island_density_exact;
use crate::sampler::ops::{MapOp, ZipOp};
use crate::sampler::point::spaghetti_rarity;
use crate::sampler::{Node, NodeId, Program, SplineNode};
use crate::volume::Volume;
use std::collections::HashMap;

/// Per-volume caches active during one exact sample_volume call: corner grids for
/// Interpolated nodes and quart grids for FlatCache nodes over the volume's extent,
/// so each grid point is evaluated once instead of once per covered block.
#[derive(Debug)]
pub(crate) struct ExactCtx {
    min: [i32; 3],
    max: [i32; 3],
    interpolated: HashMap<NodeId, (Volume, Vec<f64>)>,
    flat: HashMap<NodeId, (Volume, Vec<f64>)>,
}

fn lerp(t: f64, a: f64, b: f64) -> f64 {
    a + t * (b - a)
}

fn round_exact(rounding: Rounding, value: f64) -> f64 {
    match rounding {
        Rounding::Floor => value.floor(),
        Rounding::Ceil => value.ceil(),
        Rounding::Round => (value + 0.5).floor(),
        Rounding::Truncate => {
            if value > 0.0 {
                value.floor()
            } else {
                value.ceil()
            }
        }
    }
}

fn map_op(op: MapOp, value: f64) -> f64 {
    match op {
        MapOp::Sqrt => value.sqrt(),
        MapOp::Reciprocal => 1.0 / value,
        MapOp::Log => calcite_math::log(value),
        MapOp::Sign => {
            if value == 0.0 || value.is_nan() {
                value
            } else {
                1.0f64.copysign(value)
            }
        }
        MapOp::Round(rounding) => round_exact(rounding, value),
        MapOp::PowBase(base) => calcite_math::pow(base, value),
        MapOp::PowExponent(exponent) => calcite_math::pow(value, exponent),
    }
}

fn zip_op(op: ZipOp, left: f64, right: f64) -> f64 {
    match op {
        ZipOp::Pow => calcite_math::pow(left, right),
        ZipOp::Round(_) if right == 0.0 => left,
        ZipOp::Round(rounding) => round_exact(rounding, left / right) * right,
    }
}

impl Program {
    pub(crate) fn sample_exact_volume(&self, id: NodeId, out: &mut [f32], volume: &Volume) {
        let previous = self.exact_ctx.lock().unwrap().replace(ExactCtx {
            min: [volume.block_x(0), volume.block_y(0), volume.block_z(0)],
            max: [
                volume.block_x(volume.size_x - 1),
                volume.block_y(volume.size_y - 1),
                volume.block_z(volume.size_z - 1),
            ],
            interpolated: HashMap::new(),
            flat: HashMap::new(),
        });
        let mut index = 0;
        for x in 0..volume.size_x {
            for z in 0..volume.size_z {
                for y in 0..volume.size_y {
                    out[index] = self.sample_exact(id, volume.block_x(x), volume.block_y(y), volume.block_z(z)) as f32;
                    index += 1;
                }
            }
        }
        *self.exact_ctx.lock().unwrap() = previous;
    }

    fn compute_interpolated_grid(&self, input: NodeId, cw: i32, ch: i32) -> (Volume, Vec<f64>) {
        // Take the ctx out so nested grid computations do not borrow it recursively.
        let (min, max) = {
            let taken = self.exact_ctx.lock().unwrap().take().expect("exact volume ctx");
            let extent = (taken.min, taken.max);
            *self.exact_ctx.lock().unwrap() = Some(taken);
            extent
        };
        let align = |v: i32, cell: i32| v.div_euclid(cell) * cell;
        let (min_cx, min_cy, min_cz) = (align(min[0], cw), align(min[1], ch), align(min[2], cw));
        let corners = Volume::stepped(
            [
                (align(max[0], cw) - min_cx) / cw + 2,
                (align(max[1], ch) - min_cy) / ch + 2,
                (align(max[2], cw) - min_cz) / cw + 2,
            ],
            [min_cx, min_cy, min_cz],
            [cw, ch, cw],
        );
        let saved = self.exact_ctx.lock().unwrap().take();
        let mut values = Vec::with_capacity(corners.len());
        for ix in 0..corners.size_x {
            for iz in 0..corners.size_z {
                for iy in 0..corners.size_y {
                    values.push(self.sample_exact(input, corners.block_x(ix), corners.block_y(iy), corners.block_z(iz)));
                }
            }
        }
        *self.exact_ctx.lock().unwrap() = saved;
        (corners, values)
    }

    fn compute_flat_grid(&self, input: NodeId) -> (Volume, Vec<f64>) {
        let (min, max) = {
            let taken = self.exact_ctx.lock().unwrap().take().expect("exact volume ctx");
            let extent = (taken.min, taken.max);
            *self.exact_ctx.lock().unwrap() = Some(taken);
            extent
        };
        let (min_qx, min_qz) = (min[0] >> 2, min[2] >> 2);
        let (max_qx, max_qz) = (max[0] >> 2, max[2] >> 2);
        let quarts = Volume::stepped([max_qx - min_qx + 1, 1, max_qz - min_qz + 1], [min_qx << 2, 0, min_qz << 2], [4, 1, 4]);
        let saved = self.exact_ctx.lock().unwrap().take();
        let mut values = Vec::with_capacity(quarts.len());
        for ix in 0..quarts.size_x {
            for iz in 0..quarts.size_z {
                values.push(self.sample_exact(input, quarts.block_x(ix), 0, quarts.block_z(iz)));
            }
        }
        *self.exact_ctx.lock().unwrap() = saved;
        (quarts, values)
    }

    pub(crate) fn sample_exact(&self, id: NodeId, x: i32, y: i32, z: i32) -> f64 {
        match &self.nodes[id as usize] {
            Node::Constant(value) => f64::from(*value),
            Node::Noise { noise, xz_scale, y_scale } => {
                self.exact_noise(*noise).get(f64::from(x) * xz_scale, f64::from(y) * y_scale, f64::from(z) * xz_scale)
            }
            Node::ShiftedXz { shift_x, shift_z, noise, xz_scale, y_scale } => {
                let noise_x = f64::from(x) * xz_scale + self.sample_exact(*shift_x, x, y, z);
                let noise_y = f64::from(y) * y_scale;
                let noise_z = f64::from(z) * xz_scale + self.sample_exact(*shift_z, x, y, z);
                self.exact_noise(*noise).get(noise_x, noise_y, noise_z)
            }
            Node::ShiftedXyz { shift, noise, xz_scale, y_scale } => {
                let noise_x = f64::from(x) * xz_scale + self.sample_exact(shift[0], x, y, z);
                let noise_y = f64::from(y) * y_scale + self.sample_exact(shift[1], x, y, z);
                let noise_z = f64::from(z) * xz_scale + self.sample_exact(shift[2], x, y, z);
                self.exact_noise(*noise).get(noise_x, noise_y, noise_z)
            }
            Node::ShiftB(noise) => self.exact_noise(*noise).get(f64::from(z) * 0.25, f64::from(x) * 0.25, 0.0) * 4.0,
            Node::EndIslands { full } => island_density_exact(self.islands(), x, z, *full),
            Node::Distance([px, py, pz], metric) => {
                let [dx, dy, dz] = [f64::from(px.wrapping_sub(x)), f64::from(py.wrapping_sub(y)), f64::from(pz.wrapping_sub(z))];
                match metric {
                    Metric::Euclidean => (dx * dx + dy * dy + dz * dz).sqrt(),
                    Metric::EuclideanSquared => dx * dx + dy * dy + dz * dz,
                    Metric::Manhattan => dx.abs() + dy.abs() + dz.abs(),
                    Metric::Chebyshev => dx.abs().max(dy.abs()).max(dz.abs()),
                }
            }
            Node::Gradient(gradient) => {
                let coordinate = gradient.axis.choose(x, y, z);
                let span = gradient.to.wrapping_sub(gradient.from);
                match gradient.tiling {
                    // 1.21.1's YClampedGradient: Mth.clampedMap in double.
                    Tiling::ClampToEdge => {
                        let t = ((f64::from(coordinate) - f64::from(gradient.from)) / f64::from(span)).clamp(0.0, 1.0);
                        let to_value = f64::from(gradient.from_value) + f64::from(span) * f64::from(gradient.factor);
                        lerp(t, f64::from(gradient.from_value), to_value)
                    }
                    Tiling::Repeat => {
                        let local = (coordinate.wrapping_sub(gradient.from)).rem_euclid(span);
                        f64::from(gradient.from_value) + f64::from(local) * f64::from(gradient.factor)
                    }
                    Tiling::MirroredRepeat => {
                        let relative = coordinate.wrapping_sub(gradient.from);
                        let tile = relative.div_euclid(span);
                        let local = relative.rem_euclid(span);
                        let steps = if tile & 1 == 0 { local } else { span.wrapping_sub(local) };
                        f64::from(gradient.from_value) + f64::from(steps) * f64::from(gradient.factor)
                    }
                }
            }
            Node::Map(input, op) => map_op(*op, self.sample_exact(*input, x, y, z)),
            Node::Zip(left, right, op) => {
                let left = self.sample_exact(*left, x, y, z);
                let right = self.sample_exact(*right, x, y, z);
                zip_op(*op, left, right)
            }
            Node::External(_, fallback) => f64::from(*fallback),
            Node::Abs(input) => self.sample_exact(*input, x, y, z).abs(),
            Node::Square(input) => {
                let v = self.sample_exact(*input, x, y, z);
                v * v
            }
            Node::Cube(input) => {
                let v = self.sample_exact(*input, x, y, z);
                v * v * v
            }
            Node::LeakyRelu(input, factor) => {
                let v = self.sample_exact(*input, x, y, z);
                if v > 0.0 { v } else { v * f64::from(*factor) }
            }
            Node::Negate(input) => -self.sample_exact(*input, x, y, z),
            Node::Squeeze(input) => {
                let clamped = self.sample_exact(*input, x, y, z).clamp(-1.0, 1.0);
                clamped / 2.0 - clamped * clamped * clamped / 24.0
            }
            Node::Add(left, right) => self.sample_exact(*left, x, y, z) + self.sample_exact(*right, x, y, z),
            Node::ConstAdd(input, constant) => self.sample_exact(*input, x, y, z) + f64::from(*constant),
            Node::Sub(left, right) => self.sample_exact(*left, x, y, z) - self.sample_exact(*right, x, y, z),
            Node::ConstSub(constant, input) => f64::from(*constant) - self.sample_exact(*input, x, y, z),
            Node::Mul(left, right) => self.sample_exact(*left, x, y, z) * self.sample_exact(*right, x, y, z),
            Node::ConstMul(input, constant) => self.sample_exact(*input, x, y, z) * f64::from(*constant),
            Node::Div(left, right) => self.sample_exact(*left, x, y, z) / self.sample_exact(*right, x, y, z),
            Node::ConstDiv(constant, input) => f64::from(*constant) / self.sample_exact(*input, x, y, z),
            Node::Min(left, right, _) => self.sample_exact(*left, x, y, z).min(self.sample_exact(*right, x, y, z)),
            Node::ConstMin(input, constant) => self.sample_exact(*input, x, y, z).min(f64::from(*constant)),
            Node::Max(left, right, _) => self.sample_exact(*left, x, y, z).max(self.sample_exact(*right, x, y, z)),
            Node::ConstMax(input, constant) => self.sample_exact(*input, x, y, z).max(f64::from(*constant)),
            Node::Clamp(input, min, max) => {
                let v = self.sample_exact(*input, x, y, z);
                v.max(f64::from(*min)).min(f64::from(*max))
            }
            Node::Lerp(alpha, first, second) => {
                let t = self.sample_exact(*alpha, x, y, z);
                lerp(t, self.sample_exact(*first, x, y, z), self.sample_exact(*second, x, y, z))
            }
            Node::LerpConstFirst(alpha, first, second) => {
                let t = self.sample_exact(*alpha, x, y, z);
                lerp(t, f64::from(*first), self.sample_exact(*second, x, y, z))
            }
            Node::LerpConstSecond(alpha, first, second) => {
                let t = self.sample_exact(*alpha, x, y, z);
                lerp(t, self.sample_exact(*first, x, y, z), f64::from(*second))
            }
            Node::RangeChoice { input, min, max, in_range, out_of_range } => {
                let v = self.sample_exact(*input, x, y, z);
                if v >= f64::from(*min) && v < f64::from(*max) {
                    self.sample_exact(*in_range, x, y, z)
                } else {
                    self.sample_exact(*out_of_range, x, y, z)
                }
            }
            Node::RangeChoiceConst { input, min, max, in_range, out_of_range } => {
                let v = self.sample_exact(*input, x, y, z);
                if v >= f64::from(*min) && v < f64::from(*max) {
                    f64::from(*in_range)
                } else {
                    f64::from(*out_of_range)
                }
            }
            Node::IntervalSelect { input, thresholds, functions } => {
                let v = self.sample_exact(*input, x, y, z);
                let index = thresholds.iter().position(|t| v < f64::from(*t)).unwrap_or(thresholds.len());
                self.sample_exact(functions[index], x, y, z)
            }
            Node::IntervalSelectSingle { input, threshold, below, above } => {
                let v = self.sample_exact(*input, x, y, z);
                if v < f64::from(*threshold) {
                    self.sample_exact(*below, x, y, z)
                } else {
                    self.sample_exact(*above, x, y, z)
                }
            }
            Node::Cache { input, .. } => self.sample_exact(*input, x, y, z),
            Node::BlendDensity(input) => self.sample_exact(*input, x, y, z),
            Node::Upscale { input, upscaler } => self.sample_upscaled_exact(*input, upscaler, [x, y, z]),
            Node::UpscaleNearest { input, cells } => {
                let snap = |block: i32, cell: i32| block.div_euclid(cell).wrapping_mul(cell);
                self.sample_exact(*input, snap(x, cells[0]), snap(y, cells[1]), snap(z, cells[2]))
            }
            Node::WarpConst { input, offset } => self.sample_exact(*input, x.wrapping_add(offset[0]), y.wrapping_add(offset[1]), z.wrapping_add(offset[2])),
            Node::WarpXz { input, offset_x, offset_z } => {
                let shift_x = self.sample_exact(*offset_x, x, y, z) as i32;
                let shift_z = self.sample_exact(*offset_z, x, y, z) as i32;
                self.sample_exact(*input, x.wrapping_add(shift_x), 0, z.wrapping_add(shift_z))
            }
            Node::Warp { input, offsets } => {
                let shift = offsets.map(|offset| self.sample_exact(offset, x, y, z) as i32);
                self.sample_exact(*input, x.wrapping_add(shift[0]), y.wrapping_add(shift[1]), z.wrapping_add(shift[2]))
            }
            Node::SliceX(input, slice) => self.sample_exact(*input, *slice, y, z),
            Node::SliceY(input, slice) => self.sample_exact(*input, x, *slice, z),
            Node::SliceZ(input, slice) => self.sample_exact(*input, x, y, *slice),
            Node::SliceXz(input, slice_x, slice_z) => self.sample_exact(*input, *slice_x, y, *slice_z),
            Node::FindTopSurface { density, upper_bound, lower_bound, cell_height } => {
                let upper = self.sample_exact(*upper_bound, x, y, z);
                let top = (upper / f64::from(*cell_height)).floor() as i32 * (*cell_height);
                if top <= *lower_bound {
                    return f64::from(*lower_bound);
                }
                let mut probe = top;
                while probe >= *lower_bound {
                    if self.sample_exact(*density, x, probe, z) > 0.0 {
                        return f64::from(probe);
                    }
                    probe = probe.wrapping_sub(*cell_height);
                }
                f64::from(*lower_bound)
            }
            Node::Spline(spline) => self.sample_spline_exact(*spline, x, y, z),
            Node::Interpolated { input, cell_width, cell_height } => {
                let (cw, ch) = (*cell_width, *cell_height);
                if self.exact_ctx.lock().unwrap().is_some() {
                    // Grid path: ensure the corner grid exists, then lerp from it.
                    if self.exact_ctx.lock().unwrap().as_ref().unwrap().interpolated.get(&id).is_none() {
                        let grid = self.compute_interpolated_grid(*input, cw, ch);
                        self.exact_ctx.lock().unwrap().as_mut().unwrap().interpolated.insert(id, grid);
                    }
                    let ctx = self.exact_ctx.lock().unwrap();
                    let (corners, values) = &ctx.as_ref().unwrap().interpolated[&id];
                    let bx = x.div_euclid(cw) * cw;
                    let by = y.div_euclid(ch) * ch;
                    let bz = z.div_euclid(cw) * cw;
                    let (fx, fy, fz) = ((x - bx) as f64 / cw as f64, (y - by) as f64 / ch as f64, (z - bz) as f64 / cw as f64);
                    let (ix, iy, iz) = ((bx - corners.min_x) / cw, (by - corners.min_y) / ch, (bz - corners.min_z) / cw);
                    let at = |dx: i32, dy: i32, dz: i32| values[corners.index(ix + dx, iy + dy, iz + dz)];
                    let xz00 = lerp(fy, at(0, 0, 0), at(0, 1, 0));
                    let xz10 = lerp(fy, at(1, 0, 0), at(1, 1, 0));
                    let xz01 = lerp(fy, at(0, 0, 1), at(0, 1, 1));
                    let xz11 = lerp(fy, at(1, 0, 1), at(1, 1, 1));
                    lerp(fz, lerp(fx, xz00, xz10), lerp(fx, xz01, xz11))
                } else {
                    let (bx, by, bz) = (x.div_euclid(cw) * cw, y.div_euclid(ch) * ch, z.div_euclid(cw) * cw);
                    let mut corner = |dx: i32, dy: i32, dz: i32| self.sample_exact(*input, bx + dx * cw, by + dy * ch, bz + dz * cw);
                    let (fx, fy, fz) = ((x - bx) as f64 / cw as f64, (y - by) as f64 / ch as f64, (z - bz) as f64 / cw as f64);
                    let xz00 = lerp(fy, corner(0, 0, 0), corner(0, 1, 0));
                    let xz10 = lerp(fy, corner(1, 0, 0), corner(1, 1, 0));
                    let xz01 = lerp(fy, corner(0, 0, 1), corner(0, 1, 1));
                    let xz11 = lerp(fy, corner(1, 0, 1), corner(1, 1, 1));
                    lerp(fz, lerp(fx, xz00, xz10), lerp(fx, xz01, xz11))
                }
            }
            Node::FlatCache(input) => {
                if self.exact_ctx.lock().unwrap().is_some() {
                    if self.exact_ctx.lock().unwrap().as_ref().unwrap().flat.get(&id).is_none() {
                        let grid = self.compute_flat_grid(*input);
                        self.exact_ctx.lock().unwrap().as_mut().unwrap().flat.insert(id, grid);
                    }
                    let ctx = self.exact_ctx.lock().unwrap();
                    let (quarts, values) = &ctx.as_ref().unwrap().flat[&id];
                    values[quarts.index(((x >> 2) << 2) - quarts.min_x >> 2, 0, (((z >> 2) << 2) - quarts.min_z) >> 2)]
                } else {
                    self.sample_exact(*input, (x >> 2) << 2, 0, (z >> 2) << 2)
                }
            }
            Node::WeirdScaledSampler { input, noise, mapper } => {
                let rarity = spaghetti_rarity(*mapper, self.sample_exact(*input, x, y, z));
                rarity * self.exact_noise(*noise).get(f64::from(x) / rarity, f64::from(y) / rarity, f64::from(z) / rarity).abs()
            }
        }
    }

    fn sample_spline_exact(&self, spline: u32, x: i32, y: i32, z: i32) -> f64 {
        let program = &self.splines[spline as usize];
        self.evaluate_spline_exact(program, &program.root, x, y, z)
    }

    fn evaluate_spline_exact(&self, program: &crate::sampler::SplineProgram, node: &SplineNode, x: i32, y: i32, z: i32) -> f64 {
        let (coordinate, locations, values, derivatives) = match node {
            SplineNode::Constant(value) => return f64::from(*value),
            SplineNode::Multipoint { coordinate, locations, values, derivatives } => (*coordinate, locations, values, derivatives),
        };
        let at = self.sample_exact(program.coordinates[coordinate], x, y, z);
        if at.is_nan() {
            return f64::NAN;
        }
        let extend = |value: f64, index: usize| {
            let derivative = f64::from(derivatives[index]);
            if derivative == 0.0 {
                value
            } else {
                value + derivative * (at - f64::from(locations[index]))
            }
        };
        let last = locations.len() - 1;
        if at <= f64::from(locations[0]) {
            let first = self.evaluate_spline_exact(program, &values[0], x, y, z);
            return extend(first, 0);
        }
        if at >= f64::from(locations[last]) {
            let end = self.evaluate_spline_exact(program, &values[last], x, y, z);
            return extend(end, last);
        }
        let mut i2 = 1;
        while i2 < last && at >= f64::from(locations[i2]) {
            i2 += 1;
        }
        let i1 = i2 - 1;
        let (x1, x2) = (f64::from(locations[i1]), f64::from(locations[i2]));
        let y1 = self.evaluate_spline_exact(program, &values[i1], x, y, z);
        let y2 = self.evaluate_spline_exact(program, &values[i2], x, y, z);
        let dx = x2 - x1;
        let dy = y2 - y1;
        let t = (at - x1) / dx;
        let a = f64::from(derivatives[i1]) * dx - dy;
        let b = -f64::from(derivatives[i2]) * dx + dy;
        lerp(t, y1, y2) + t * (1.0 - t) * lerp(t, a, b)
    }

    fn sample_upscaled_exact(&self, input: NodeId, upscaler: &crate::sampler::Upscaler, [x, y, z]: [i32; 3]) -> f64 {
        let axes = upscaler.axes;
        let in_cell = [x.rem_euclid(axes[0].cell_size), y.rem_euclid(axes[1].cell_size), z.rem_euclid(axes[2].cell_size)];
        if in_cell.iter().zip(axes).all(|(offset, axis)| *offset == 0 && axis.mode.exact_on_vertex()) {
            return self.sample_exact(input, x, y, z);
        }
        let coefficients = axes
            .iter()
            .zip(in_cell)
            .map(|(axis, offset)| upscale_coefficients(axis.mode, f64::from(offset) / f64::from(axis.cell_size)))
            .collect::<Vec<_>>();
        let counts = axes.map(|axis| axis.mode.sample_count());
        let mins = [
            x.wrapping_sub(in_cell[0]).wrapping_sub(axes[0].mode.samples_before().wrapping_mul(axes[0].cell_size)),
            y.wrapping_sub(in_cell[1]).wrapping_sub(axes[1].mode.samples_before().wrapping_mul(axes[1].cell_size)),
            z.wrapping_sub(in_cell[2]).wrapping_sub(axes[2].mode.samples_before().wrapping_mul(axes[2].cell_size)),
        ];
        let grid = |i: i32, j: i32, k: i32| {
            self.sample_exact(
                input,
                mins[0].wrapping_add(i.wrapping_mul(axes[0].cell_size)),
                mins[1].wrapping_add(j.wrapping_mul(axes[1].cell_size)),
                mins[2].wrapping_add(k.wrapping_mul(axes[2].cell_size)),
            )
        };
        // Same pass order as Upscaler::upscale_value: x, then z, then y multiplies.
        let mut after_x = vec![0.0f64; (counts[1] * counts[2]) as usize];
        for k in 0..counts[2] {
            for j in 0..counts[1] {
                let slot = (k * counts[1] + j) as usize;
                after_x[slot] = apply_coefficients(&coefficients[0], |i| grid(i, j, k));
            }
        }
        let mut after_z = vec![0.0f64; counts[1] as usize];
        for j in 0..counts[1] {
            after_z[j as usize] = apply_coefficients(&coefficients[2], |k| after_x[(k * counts[1] + j) as usize]);
        }
        apply_coefficients(&coefficients[1], |j| after_z[j as usize])
    }
}

fn apply_coefficients(coefficients: &[(usize, f64)], get: impl Fn(i32) -> f64) -> f64 {
    let mut sum = 0.0;
    for &(offset, coefficient) in coefficients {
        sum += coefficient * get(offset as i32);
    }
    sum
}

fn upscale_coefficients(mode: UpscaleMode, alpha: f64) -> Vec<(usize, f64)> {
    let square = alpha * alpha;
    let cube = square * alpha;
    match mode {
        UpscaleMode::NearestNeighbor => vec![(0, 1.0)],
        UpscaleMode::InterpolateLinear => vec![(0, 1.0 - alpha), (1, alpha)],
        UpscaleMode::InterpolateCosine => {
            let t = -(alpha * std::f64::consts::PI).cos() / 2.0 + 0.5;
            vec![(0, 1.0 - t), (1, t)]
        }
        UpscaleMode::InterpolateCubic => vec![
            (0, -0.5 * cube + square - 0.5 * alpha),
            (1, 1.5 * cube - 2.5 * square + 1.0),
            (2, -1.5 * cube + 2.0 * square + 0.5 * alpha),
            (3, 0.5 * cube - 0.5 * square),
        ],
        UpscaleMode::BSplineCubic => {
            let rest = 1.0 - alpha;
            vec![
                (0, rest * rest * rest / 6.0),
                (1, (3.0 * cube - 6.0 * square + 4.0) / 6.0),
                (2, (-3.0 * cube + 3.0 * square + 3.0 * alpha + 1.0) / 6.0),
                (3, cube / 6.0),
            ]
        }
    }
}
