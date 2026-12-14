use calcite_random::RandomSource;

pub const GRADIENT: [[f32; 3]; 16] = [
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, -1.0],
    [1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0],
    [-1.0, 1.0, 0.0],
    [0.0, -1.0, -1.0],
];
const ROUND_OFF: f64 = 33_554_432.0;
const HALF_ROUND_OFF: f64 = f64::from_bits(0x416F_FFFF_FFFF_FFFF);

#[derive(Clone, Debug)]
pub struct GradientNoise {
    perms: [u8; 256],
    pub offset_x: f64,
    pub offset_y: f64,
    pub offset_z: f64,
}

impl GradientNoise {
    pub fn new(random: &mut impl RandomSource) -> GradientNoise {
        GradientNoise::with_offset_scale(random, 256.0)
    }

    pub fn with_offset_scale(random: &mut impl RandomSource, scale: f64) -> GradientNoise {
        let offset_x = random.next_double() * scale;
        let offset_y = random.next_double() * scale;
        let offset_z = random.next_double() * scale;
        let mut perms = [0u8; 256];
        for (index, perm) in perms.iter_mut().enumerate() {
            *perm = index as u8;
        }
        for index in 0..256 {
            let offset = random.next_int_bounded(256 - index as i32) as usize;
            perms.swap(index, offset + index);
        }
        GradientNoise {
            perms,
            offset_x,
            offset_y,
            offset_z,
        }
    }

    pub fn permute(&self, x: i32) -> i32 {
        i32::from(self.perms[(x & 0xFF) as usize])
    }

    pub fn gradient(&self, x: i32) -> [f32; 3] {
        GRADIENT[(self.permute(x) & 15) as usize]
    }
}

pub fn wrap(x: f64) -> f64 {
    if (-HALF_ROUND_OFF..HALF_ROUND_OFF).contains(&x) {
        x
    } else {
        x - (x / ROUND_OFF + 0.5).floor() * ROUND_OFF
    }
}

pub fn grad_dot(hash: i32, x: f32, y: f32, z: f32) -> f32 {
    let [gx, gy, gz] = GRADIENT[(hash & 15) as usize];
    gx * x + gy * y + gz * z
}

pub fn grad_dot_f64(hash: i32, x: f64, y: f64, z: f64) -> f64 {
    let [gx, gy, gz] = GRADIENT[(hash & 15) as usize];
    f64::from(gx) * x + f64::from(gy) * y + f64::from(gz) * z
}
