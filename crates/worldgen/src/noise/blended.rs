use calcite_random::RandomSource;

use crate::interval::Interval;
use crate::mth::pow2;
use crate::noise::gradient::GradientNoise;
use crate::noise::stack::{Layer, LayerExact, NoiseStack, NoiseStackExact};

pub const SEED: &str = "minecraft:terrain";
const BASE_SCALE: f64 = 684.412;
const LIMIT_FACTOR: f64 = 0.999_984_741_210_937_5;
const MAIN_FACTOR: f64 = 12.75;
const LIMIT_FIRST_OCTAVE: i32 = -15;
const MAIN_FIRST_OCTAVE: i32 = -7;

#[derive(Clone, Copy, Debug)]
pub struct BlendedNoise {
    pub xz_scale: f64,
    pub y_scale: f64,
    pub xz_factor: f64,
    pub y_factor: f64,
    pub smear: f64,
}

pub struct FbmSet {
    pub min_limit: NoiseStack,
    pub max_limit: NoiseStack,
    pub main: NoiseStack,
}

pub struct FbmSetExact {
    pub min_limit: NoiseStackExact,
    pub max_limit: NoiseStackExact,
    pub main: NoiseStackExact,
}

impl BlendedNoise {
    pub fn xz_multiplier(&self) -> f64 {
        BASE_SCALE * self.xz_scale
    }

    pub fn y_multiplier(&self) -> f64 {
        BASE_SCALE * self.y_scale
    }

    pub fn create(&self, random: &mut impl RandomSource) -> FbmSet {
        let limit_smear = self.y_multiplier() * self.smear;
        let main_smear = limit_smear / self.y_factor;
        let min_limit = fbm(random, LIMIT_FIRST_OCTAVE, limit_smear, LIMIT_FACTOR);
        let max_limit = fbm(random, LIMIT_FIRST_OCTAVE, limit_smear, LIMIT_FACTOR);
        let main = fbm(random, MAIN_FIRST_OCTAVE, main_smear, MAIN_FACTOR);
        FbmSet {
            min_limit,
            max_limit,
            main,
        }
    }

    pub fn create_exact(&self, random: &mut impl RandomSource) -> FbmSetExact {
        let limit_smear = self.y_multiplier() * self.smear;
        let main_smear = limit_smear / self.y_factor;
        let min_limit = fbm_exact(random, LIMIT_FIRST_OCTAVE, limit_smear, LIMIT_FACTOR);
        let max_limit = fbm_exact(random, LIMIT_FIRST_OCTAVE, limit_smear, LIMIT_FACTOR);
        let main = fbm_exact(random, MAIN_FIRST_OCTAVE, main_smear, MAIN_FACTOR);
        FbmSetExact {
            min_limit,
            max_limit,
            main,
        }
    }

    pub fn range(&self) -> Interval {
        let smear_y = self.y_multiplier() * self.smear;
        let octaves = -LIMIT_FIRST_OCTAVE + 1;
        let mut factor = 1.0;
        let mut value_factor = LIMIT_FACTOR / (pow2(octaves) - 1.0);
        let mut range = Interval::exact(0.0);
        for _ in 0..octaves {
            let layer = Interval::symmetric(((smear_y * factor).abs() + 2.0) as f32);
            let layer = layer * Interval::exact(value_factor as f32);
            range = range + layer;
            factor /= 2.0;
            value_factor *= 2.0;
        }
        range
    }
}

fn fbm_exact(random: &mut impl RandomSource, first_octave: i32, smear_y: f64, value_factor: f64) -> NoiseStackExact {
    let octaves = -first_octave + 1;
    let mut factor = 1.0;
    let mut value_factor = value_factor / (pow2(octaves) - 1.0);
    let mut stack = NoiseStackExact::default();
    for _ in 0..octaves {
        stack.layers.push(LayerExact {
            noise: GradientNoise::new(random),
            frequency: factor,
            amplitude: value_factor,
            smear: Some(smear_y * factor),
        });
        factor /= 2.0;
        value_factor *= 2.0;
    }
    stack
}

fn fbm(random: &mut impl RandomSource, first_octave: i32, smear_y: f64, value_factor: f64) -> NoiseStack {
    let octaves = -first_octave + 1;
    let mut factor = 1.0;
    let mut value_factor = value_factor / (pow2(octaves) - 1.0);
    let mut stack = NoiseStack::default();
    for _ in 0..octaves {
        stack.layers.push(Layer {
            noise: GradientNoise::new(random),
            frequency: factor,
            amplitude: value_factor as f32,
            smear: Some(smear_y * factor),
        });
        factor /= 2.0;
        value_factor *= 2.0;
    }
    stack
}
