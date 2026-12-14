use crate::mth::sqrt;
use calcite_math::{java_clamp, java_max};
use crate::noise::SimplexNoise;

const ISLAND_THRESHOLD: f32 = -0.9;

pub fn island_density(noise: &SimplexNoise, x: i32, z: i32, full: bool) -> f32 {
    (height(noise, x / 8, z / 8, full) - 8.0) / 128.0
}

/// Exact mode: Java widens the f32 height to double for the final step.
pub fn island_density_exact(noise: &SimplexNoise, x: i32, z: i32, full: bool) -> f64 {
    (f64::from(height(noise, x / 8, z / 8, full)) - 8.0) / 128.0
}

fn height(noise: &SimplexNoise, section_x: i32, section_z: i32, full: bool) -> f32 {
    let chunk_x = section_x / 2;
    let chunk_z = section_z / 2;
    let sub_x = section_x % 2;
    let sub_z = section_z % 2;
    // 1.21.1's EndIslandDensityFunction starts from the central island's height
    // (100 - 8*dist to origin, clamped); 26.4's outer-islands variant starts at -100.
    let mut offset = if full {
        let distance = sqrt((section_x * section_x + section_z * section_z) as f32);
        java_clamp(100.0 - distance * 8.0, -100.0, 80.0)
    } else {
        -100.0
    };
    for xo in -12..=12 {
        for zo in -12..=12 {
            let total_x = i64::from(chunk_x.wrapping_add(xo));
            let total_z = i64::from(chunk_z.wrapping_add(zo));
            if total_x * total_x + total_z * total_z > 4096
                && noise.get_2d(total_x as f64, total_z as f64) < ISLAND_THRESHOLD
            {
                let size = ((total_x as f32).abs() * 3439.0 + (total_z as f32).abs() * 147.0) % 13.0
                    + 9.0;
                let dx = (sub_x - xo * 2) as f32;
                let dz = (sub_z - zo * 2) as f32;
                let candidate = java_clamp(100.0 - sqrt(dx * dx + dz * dz) * size, -100.0, 80.0);
                offset = java_max(offset, candidate);
            }
        }
    }
    offset
}
