use calcite_java::mth::cos;

use crate::context::SamplerContext;
use crate::definition::{UpscaleAxis, UpscaleMode};
use crate::interval::Interval;
use crate::sampler::{NodeId, Program};
use crate::volume::Volume;

const MAX_SAMPLES_PER_AXIS: usize = 4;

impl UpscaleMode {
    pub(crate) fn samples_before(self) -> i32 {
        match self {
            UpscaleMode::InterpolateCubic | UpscaleMode::BSplineCubic => 1,
            _ => 0,
        }
    }

    fn samples_after(self) -> i32 {
        match self {
            UpscaleMode::NearestNeighbor => 0,
            UpscaleMode::InterpolateLinear | UpscaleMode::InterpolateCosine => 1,
            UpscaleMode::InterpolateCubic | UpscaleMode::BSplineCubic => 2,
        }
    }

    pub(crate) fn exact_on_vertex(self) -> bool {
        self != UpscaleMode::BSplineCubic
    }

    pub(crate) fn sample_count(self) -> i32 {
        self.samples_before() + 1 + self.samples_after()
    }
}

#[derive(Clone, Copy, Debug)]
struct Coefficients {
    len: usize,
    values: [f32; 4],
}

impl Coefficients {
    fn compute(mode: UpscaleMode, alpha: f32) -> Coefficients {
        match mode {
            UpscaleMode::NearestNeighbor => Coefficients { len: 1, values: [1.0, 0.0, 0.0, 0.0] },
            UpscaleMode::InterpolateLinear => linear(alpha),
            UpscaleMode::InterpolateCosine => linear(-(cos(f64::from(std::f32::consts::PI * alpha)) - 1.0) / 2.0),
            UpscaleMode::InterpolateCubic => {
                let (square, cube) = (alpha * alpha, alpha * alpha * alpha);
                Coefficients {
                    len: 4,
                    values: [
                        -0.5 * cube + square - 0.5 * alpha,
                        1.5 * cube - 2.5 * square + 1.0,
                        -1.5 * cube + 2.0 * square + 0.5 * alpha,
                        0.5 * cube - 0.5 * square,
                    ],
                }
            }
            UpscaleMode::BSplineCubic => {
                let (square, cube) = (alpha * alpha, alpha * alpha * alpha);
                let rest = 1.0 - alpha;
                Coefficients {
                    len: 4,
                    values: [
                        rest * rest * rest / 6.0,
                        (3.0 * cube - 6.0 * square + 4.0) / 6.0,
                        (-3.0 * cube + 3.0 * square + 3.0 * alpha + 1.0) / 6.0,
                        cube / 6.0,
                    ],
                }
            }
        }
    }

    fn multiply(&self, samples: &[f32], start: usize, stride: usize) -> f32 {
        let [c1, c2, c3, c4] = self.values;
        match self.len {
            1 => samples[start],
            2 => c1 * samples[start] + c2 * samples[start + stride],
            _ => c1 * samples[start] + c2 * samples[start + stride] + c3 * samples[start + 2 * stride] + c4 * samples[start + 3 * stride],
        }
    }

    fn modify_range(&self, input: Interval) -> Interval {
        self.values[..self.len]
            .iter()
            .fold(Interval::exact(0.0), |sum, coefficient| sum + Interval::exact(*coefficient) * input)
    }
}

fn linear(alpha: f32) -> Coefficients {
    Coefficients { len: 2, values: [1.0 - alpha, alpha, 0.0, 0.0] }
}

fn table(cell_size: i32, mode: UpscaleMode) -> Box<[Coefficients]> {
    (0..cell_size).map(|index| Coefficients::compute(mode, index as f32 / cell_size as f32)).collect()
}

pub(crate) fn modify_range(input: Interval, axis: UpscaleAxis) -> Interval {
    Interval::encapsulating(table(axis.cell_size, axis.mode).iter().map(|coefficients| coefficients.modify_range(input)))
}

#[derive(Clone, Copy, Debug)]
struct AxisPlan {
    mode: UpscaleMode,
    exactly_aligned: bool,
    cell_sample_count: i32,
    cell_sample_min_block: i32,
    cell_sample_step: i32,
    cell_output_count: i32,
    min_cell_output: i32,
    cell_size: i32,
}

fn plan_upsample(axis: UpscaleAxis, output_min_block: i32, output_size: i32, output_step: i32) -> Option<AxisPlan> {
    let cell = axis.cell_size;
    let step = if output_size == 1 { cell } else { output_step };
    let output_max_block = output_min_block.wrapping_add((output_size - 1).wrapping_mul(step));
    let min_vertex_aligned = output_min_block % cell == 0;
    let max_vertex_aligned = output_max_block % cell == 0;
    if step % cell == 0 && min_vertex_aligned && axis.mode.exact_on_vertex() {
        return Some(AxisPlan {
            mode: UpscaleMode::NearestNeighbor,
            exactly_aligned: true,
            cell_sample_count: output_size,
            cell_sample_min_block: output_min_block,
            cell_sample_step: step,
            cell_output_count: output_size,
            min_cell_output: 0,
            cell_size: 1,
        });
    }
    if cell % step != 0 {
        return None;
    }
    let min_cell = output_min_block.div_euclid(cell);
    let max_cell = output_max_block.div_euclid(cell);
    let min_sample_cell = min_cell - axis.mode.samples_before();
    let skipped_last = i32::from(axis.mode.exact_on_vertex() && max_vertex_aligned);
    let max_sample_cell = max_cell + (axis.mode.samples_after() - skipped_last).max(0);
    let min_cell_block_relative = min_cell.wrapping_mul(cell).wrapping_sub(output_min_block);
    let (min_cell_output, cell_size) = if step != 1 && output_size != 1 {
        if min_cell_block_relative % step != 0 {
            return None;
        }
        (min_cell_block_relative / step, cell / step)
    } else {
        (min_cell_block_relative, cell)
    };
    Some(AxisPlan {
        mode: axis.mode,
        exactly_aligned: false,
        cell_sample_count: max_sample_cell - min_sample_cell + 1,
        cell_sample_min_block: min_sample_cell.wrapping_mul(cell),
        cell_sample_step: cell,
        cell_output_count: max_cell - min_cell + 1,
        min_cell_output,
        cell_size,
    })
}

#[derive(Debug)]
pub struct Upscaler {
    pub(crate) axes: [UpscaleAxis; 3],
    counts: [usize; 3],
    tables: [Box<[Coefficients]>; 3],
    inverse_y: f32,
    inverse_z: f32,
}

struct Scratch {
    samples: [f32; MAX_SAMPLES_PER_AXIS * MAX_SAMPLES_PER_AXIS * MAX_SAMPLES_PER_AXIS],
    x: [f32; MAX_SAMPLES_PER_AXIS * MAX_SAMPLES_PER_AXIS],
    z: [f32; MAX_SAMPLES_PER_AXIS],
}

struct Ranges {
    y: [i32; 2],
    z: [i32; 2],
}

impl Upscaler {
    pub fn new(axes: [UpscaleAxis; 3]) -> Upscaler {
        Upscaler {
            axes,
            counts: axes.map(|axis| axis.mode.sample_count() as usize),
            tables: axes.map(|axis| table(axis.cell_size, axis.mode)),
            inverse_y: 1.0 / axes[1].cell_size as f32,
            inverse_z: 1.0 / axes[2].cell_size as f32,
        }
    }

    fn stride_x(&self) -> usize {
        self.counts[2] * self.counts[1]
    }

    fn stride_z(&self) -> usize {
        self.counts[1]
    }

    fn upscale_value(&self, [x, y, z]: [i32; 3], cells: &[f32]) -> f32 {
        let (stride_x, stride_z) = (self.stride_x(), self.stride_z());
        let coefficients_x = &self.tables[0][x as usize];
        let mut samples_x = [0.0; MAX_SAMPLES_PER_AXIS * MAX_SAMPLES_PER_AXIS];
        for (index, sample) in samples_x.iter_mut().enumerate().take(stride_x) {
            *sample = coefficients_x.multiply(cells, index, stride_x);
        }
        let coefficients_z = &self.tables[2][z as usize];
        let mut samples_z = [0.0; MAX_SAMPLES_PER_AXIS];
        for (index, sample) in samples_z.iter_mut().enumerate().take(stride_z) {
            *sample = coefficients_z.multiply(&samples_x, index, stride_z);
        }
        self.tables[1][y as usize].multiply(&samples_z, 0, 1)
    }

    fn upscale_volume(&self, [x, y, z]: &[AxisPlan; 3], out: &mut [f32], volume: &Volume, cells: &[f32], cell_volume: &Volume) {
        let counts = self.counts.map(|count| count as i32);
        let (stride_x, stride_z) = (self.stride_x(), self.stride_z());
        let mut scratch = Scratch {
            samples: [0.0; MAX_SAMPLES_PER_AXIS * MAX_SAMPLES_PER_AXIS * MAX_SAMPLES_PER_AXIS],
            x: [0.0; MAX_SAMPLES_PER_AXIS * MAX_SAMPLES_PER_AXIS],
            z: [0.0; MAX_SAMPLES_PER_AXIS],
        };
        let [cell_x_size, cell_y_size, cell_z_size] = self.axes.map(|axis| axis.cell_size);
        for cell_z in 0..z.cell_output_count {
            let output_z = z.min_cell_output + cell_z * cell_z_size;
            for cell_x in 0..x.cell_output_count {
                let output_x = x.min_cell_output + cell_x * cell_x_size;
                for offset_x in 0..counts[0] {
                    let sample_x = (cell_x + offset_x).min(cell_volume.size_x - 1);
                    for offset_z in 0..counts[2] {
                        let sample_z = (cell_z + offset_z).min(cell_volume.size_z - 1);
                        for offset_y in 0..counts[1] {
                            let sample_y = offset_y.min(cell_volume.size_y - 1);
                            let index = offset_x as usize * stride_x + offset_y as usize + offset_z as usize * stride_z;
                            scratch.samples[index] = cells[cell_volume.index(sample_x, sample_y, sample_z)];
                        }
                    }
                }
                self.fill_cell(out, volume, [output_x, y.min_cell_output, output_z], &mut scratch);
                for cell_y in 1..y.cell_output_count {
                    let output_y = y.min_cell_output + cell_y * cell_y_size;
                    let new_offset_y = counts[1] - 1;
                    let new_sample_y = (cell_y + new_offset_y).min(cell_volume.size_y - 1);
                    for offset_x in 0..counts[0] {
                        let sample_x = (cell_x + offset_x).min(cell_volume.size_x - 1);
                        for offset_z in 0..counts[2] {
                            let sample_z = (cell_z + offset_z).min(cell_volume.size_z - 1);
                            let column = offset_x as usize * stride_x + offset_z as usize * stride_z;
                            scratch.samples.copy_within(column + 1..column + counts[1] as usize, column);
                            scratch.samples[column + new_offset_y as usize] = cells[cell_volume.index(sample_x, new_sample_y, sample_z)];
                        }
                    }
                    self.fill_cell(out, volume, [output_x, output_y, output_z], &mut scratch);
                }
            }
        }
    }

    fn fill_cell(&self, out: &mut [f32], volume: &Volume, [output_x, output_y, output_z]: [i32; 3], scratch: &mut Scratch) {
        let [cell_x, cell_y, cell_z] = self.axes.map(|axis| axis.cell_size);
        let first = |cell: i32, output: i32| if cell == 1 { 0 } else { 0.max(-output) };
        let last = |cell: i32, output: i32, size: i32| if cell == 1 { 0 } else { cell.min(size - output) - 1 };
        let [x0, y0, z0] = [first(cell_x, output_x), first(cell_y, output_y), first(cell_z, output_z)];
        let x1 = last(cell_x, output_x, volume.size_x);
        let ranges = Ranges {
            y: [y0, last(cell_y, output_y, volume.size_y)],
            z: [z0, last(cell_z, output_z, volume.size_z)],
        };
        let stride_x = self.stride_x();
        let mut index = volume.index(output_x + x0, output_y + y0, output_z + z0);
        for x in x0..=x1 {
            let coefficients = &self.tables[0][x as usize];
            for sample in 0..stride_x {
                scratch.x[sample] = coefficients.multiply(&scratch.samples, sample, stride_x);
            }
            self.fill_cell_zy(out, scratch, &ranges, index, volume.stride_z());
            index = index.wrapping_add(volume.stride_x());
        }
    }

    fn fill_cell_zy(&self, out: &mut [f32], scratch: &mut Scratch, ranges: &Ranges, mut index: usize, stride: usize) {
        let [z0, z1] = ranges.z;
        if self.axes[2].mode == UpscaleMode::InterpolateLinear && self.axes[1].mode == UpscaleMode::NearestNeighbor {
            let (v0, v1) = (scratch.x[0], scratch.x[1]);
            let step = (v1 - v0) * self.inverse_z;
            for z in z0..=z1 {
                scratch.z[0] = v0 + step * z as f32;
                self.fill_cell_y(out, &scratch.z, ranges.y, index);
                index = index.wrapping_add(stride);
            }
        } else {
            let stride_z = self.stride_z();
            for z in z0..=z1 {
                let coefficients = &self.tables[2][z as usize];
                for sample in 0..stride_z {
                    scratch.z[sample] = coefficients.multiply(&scratch.x, sample, stride_z);
                }
                self.fill_cell_y(out, &scratch.z, ranges.y, index);
                index = index.wrapping_add(stride);
            }
        }
    }

    fn fill_cell_y(&self, out: &mut [f32], samples: &[f32], [y0, y1]: [i32; 2], index: usize) {
        let column = &mut out[index..index + (y1 - y0 + 1) as usize];
        match self.axes[1].mode {
            UpscaleMode::NearestNeighbor => column.fill(samples[0]),
            UpscaleMode::InterpolateLinear => {
                let (v0, v1) = (samples[0], samples[1]);
                let step = (v1 - v0) * self.inverse_y;
                for (value, y) in column.iter_mut().zip(y0..) {
                    *value = v0 + step * y as f32;
                }
            }
            _ => {
                for (value, coefficients) in column.iter_mut().zip(&self.tables[1][y0 as usize..]) {
                    *value = coefficients.multiply(samples, 0, 1);
                }
            }
        }
    }
}

impl Program {
    pub(crate) fn sample_upscaled(&self, ctx: &mut SamplerContext, input: NodeId, upscaler: &Upscaler, [x, y, z]: [i32; 3]) -> f32 {
        let axes = upscaler.axes;
        let in_cell = [x.rem_euclid(axes[0].cell_size), y.rem_euclid(axes[1].cell_size), z.rem_euclid(axes[2].cell_size)];
        if in_cell.iter().zip(axes).all(|(offset, axis)| *offset == 0 && axis.mode.exact_on_vertex()) {
            return self.sample(ctx, input, x, y, z);
        }
        let min = |block: i32, offset: i32, axis: UpscaleAxis| {
            block.wrapping_sub(offset).wrapping_sub(axis.mode.samples_before().wrapping_mul(axis.cell_size))
        };
        let volume = Volume::stepped(
            axes.map(|axis| axis.mode.sample_count()),
            [min(x, in_cell[0], axes[0]), min(y, in_cell[1], axes[1]), min(z, in_cell[2], axes[2])],
            axes.map(|axis| axis.cell_size),
        );
        let mut cells = ctx.take(volume.len());
        self.sample_volume(ctx, input, &mut cells, &volume);
        let value = upscaler.upscale_value(in_cell, &cells);
        ctx.give(cells);
        value
    }

    pub(crate) fn upscaled_volume(&self, ctx: &mut SamplerContext, input: NodeId, upscaler: &Upscaler, out: &mut [f32], volume: &Volume) {
        let [x, y, z] = upscaler.axes;
        let plans = [
            plan_upsample(x, volume.min_x, volume.size_x, volume.step_x),
            plan_upsample(y, volume.min_y, volume.size_y, volume.step_y),
            plan_upsample(z, volume.min_z, volume.size_z, volume.step_z),
        ];
        if let [Some(x), Some(y), Some(z)] = plans {
            return self.sample_and_upscale(ctx, input, upscaler, out, volume, &[x, y, z]);
        }
        let blocks = Volume::blocks(
            [
                (volume.size_x - 1) * volume.step_x + 1,
                (volume.size_y - 1) * volume.step_y + 1,
                (volume.size_z - 1) * volume.step_z + 1,
            ],
            [volume.min_x, volume.min_y, volume.min_z],
        );
        let block_plans = [
            plan_upsample(x, blocks.min_x, blocks.size_x, 1),
            plan_upsample(y, blocks.min_y, blocks.size_y, 1),
            plan_upsample(z, blocks.min_z, blocks.size_z, 1),
        ]
        .map(|plan| plan.expect("every axis plans at block resolution"));
        let mut values = ctx.take(blocks.len());
        self.sample_and_upscale(ctx, input, upscaler, &mut values, &blocks, &block_plans);
        for x in 0..volume.size_x {
            for z in 0..volume.size_z {
                for y in 0..volume.size_y {
                    out[volume.index(x, y, z)] = values[blocks.index(x * volume.step_x, y * volume.step_y, z * volume.step_z)];
                }
            }
        }
        ctx.give(values);
    }

    fn sample_and_upscale(
        &self,
        ctx: &mut SamplerContext,
        input: NodeId,
        upscaler: &Upscaler,
        out: &mut [f32],
        volume: &Volume,
        plans: &[AxisPlan; 3],
    ) {
        if plans.iter().all(|plan| plan.exactly_aligned) {
            return self.sample_volume(ctx, input, out, volume);
        }
        let cell_volume = Volume::stepped(
            plans.map(|plan| plan.cell_sample_count),
            plans.map(|plan| plan.cell_sample_min_block),
            plans.map(|plan| plan.cell_sample_step),
        );
        let mut cells = ctx.take(cell_volume.len());
        self.sample_corners(ctx, input, &mut cells, &cell_volume);
        let wanted = plans.map(|plan| UpscaleAxis { mode: plan.mode, cell_size: plan.cell_size });
        if wanted == upscaler.axes {
            upscaler.upscale_volume(plans, out, volume, &cells, &cell_volume);
        } else {
            Upscaler::new(wanted).upscale_volume(plans, out, volume, &cells, &cell_volume);
        }
        ctx.give(cells);
    }

    pub(crate) fn sample_nearest(&self, ctx: &mut SamplerContext, input: NodeId, cells: [i32; 3], [x, y, z]: [i32; 3]) -> f32 {
        let snap = |block: i32, cell: i32| block.div_euclid(cell).wrapping_mul(cell);
        self.sample(ctx, input, snap(x, cells[0]), snap(y, cells[1]), snap(z, cells[2]))
    }

    pub(crate) fn nearest_volume(&self, ctx: &mut SamplerContext, input: NodeId, cells: [i32; 3], out: &mut [f32], volume: &Volume) {
        if volume.fits_on_grid(cells) {
            return self.sample_volume(ctx, input, out, volume);
        }
        let mins = [volume.min_x, volume.min_y, volume.min_z];
        let maxes = [volume.max_x(), volume.max_y(), volume.max_z()];
        let min_cells = [0, 1, 2].map(|axis| mins[axis].div_euclid(cells[axis]));
        let max_cells = [0, 1, 2].map(|axis| maxes[axis].div_euclid(cells[axis]));
        let cell_volume = Volume::stepped(
            [0, 1, 2].map(|axis| max_cells[axis] - min_cells[axis] + 1),
            [0, 1, 2].map(|axis| min_cells[axis].wrapping_mul(cells[axis])),
            cells,
        );
        let mut values = ctx.take(cell_volume.len());
        self.sample_volume(ctx, input, &mut values, &cell_volume);
        let [first_x, first_y, first_z] = [0, 1, 2].map(|axis| mins[axis].rem_euclid(cells[axis]));
        let mut index = 0;
        let (mut cell_x, mut x_in_cell) = (0, first_x);
        for _ in 0..volume.size_x {
            let (mut cell_z, mut z_in_cell) = (0, first_z);
            for _ in 0..volume.size_z {
                let mut y_in_cell = first_y;
                let mut cell_index = cell_volume.index(cell_x, 0, cell_z);
                let mut value = values[cell_index];
                for _ in 0..volume.size_y {
                    if y_in_cell >= cells[1] {
                        let step = y_in_cell / cells[1];
                        cell_index += step as usize;
                        y_in_cell -= step * cells[1];
                        value = values[cell_index];
                    }
                    out[index] = value;
                    index += 1;
                    y_in_cell += volume.step_y;
                }
                z_in_cell += volume.step_z;
                if z_in_cell >= cells[2] {
                    let step = z_in_cell / cells[2];
                    cell_z += step;
                    z_in_cell -= step * cells[2];
                }
            }
            x_in_cell += volume.step_x;
            if x_in_cell >= cells[0] {
                let step = x_in_cell / cells[0];
                cell_x += step;
                x_in_cell -= step * cells[0];
            }
        }
        ctx.give(values);
    }
}
