use calcite_random::{LegacyRandom, PositionalRandomFactory, RandomSource};

use crate::definition::{NoiseDef, Normalization};
use crate::interval::Interval;
use crate::mth::{kahan_sum, pow2};
use crate::noise::gradient::GradientNoise;
use crate::noise::stack::{NoiseStack, NoiseStackExact};

const INPUT_FACTOR: f64 = 1.018_126_888_217_522_7;
const TARGET_DEVIATION: f64 = 0.333_333_333_333_333_3;
const PERLIN_DEVIATION: f64 = 0.270_224_783_124_521_1;
const SKIPPED_OCTAVE_DRAWS: i32 = 262;

struct OctaveInfo {
    index: i32,
    frequency: f64,
    amplitude: f64,
}

pub struct NormalNoise {
    def: &'static NoiseDef,
    octaves: Vec<OctaveInfo>,
    normalization: f64,
    range: Interval,
}

impl NormalNoise {
    pub fn new(def: &'static NoiseDef) -> NormalNoise {
        let octaves = build_octaves(def);
        let mut target_amplitude = kahan_sum(octaves.iter().map(|octave| octave.amplitude.abs()));
        let mut normalization = normalization_factor(target_amplitude, &octaves);
        if def.normalize == Normalization::Legacy && normalization != 0.0 {
            let parity = parity_normalization(def);
            target_amplitude *= parity / normalization;
            normalization = parity;
        }
        let range = Interval::symmetric((target_amplitude * TARGET_DEVIATION * 6.0) as f32);
        NormalNoise {
            def,
            octaves,
            normalization,
            range,
        }
    }

    pub fn range(&self) -> Interval {
        self.range
    }

    pub fn create<R: RandomSource>(&self, random: &mut R) -> NoiseStack {
        let first = random.fork_positional();
        let second = random.fork_positional();
        let mut stack = NoiseStack::default();
        for octave in &self.octaves {
            let seed = format!("octave_{}", octave.index);
            let first_noise = GradientNoise::new(&mut first.from_hash_of(&seed));
            let second_noise = GradientNoise::new(&mut second.from_hash_of(&seed));
            let value_factor = (self.normalization * octave.amplitude) as f32;
            stack.add(first_noise, octave.frequency, value_factor);
            stack.add(second_noise, octave.frequency * INPUT_FACTOR, value_factor);
        }
        stack
    }

    pub fn create_exact<R: RandomSource>(&self, random: &mut R) -> NoiseStackExact {
        let first = random.fork_positional();
        let second = random.fork_positional();
        let mut stack = NoiseStackExact::default();
        for octave in &self.octaves {
            let seed = format!("octave_{}", octave.index);
            let first_noise = GradientNoise::new(&mut first.from_hash_of(&seed));
            let second_noise = GradientNoise::new(&mut second.from_hash_of(&seed));
            let value_factor = self.normalization * octave.amplitude;
            stack.add(first_noise, octave.frequency, value_factor);
            stack.add(second_noise, octave.frequency * INPUT_FACTOR, value_factor);
        }
        stack
    }

    pub fn create_legacy_nether(&self, random: &mut LegacyRandom) -> NoiseStack {
        let ones = vec![1.0; self.def.octave_count as usize];
        let amplitudes = if self.def.amplitudes.is_empty() {
            &ones
        } else {
            self.def.amplitudes
        };
        let first = legacy_fbm(random, self.def.first_octave, amplitudes);
        let second = legacy_fbm(random, self.def.first_octave, amplitudes);
        let value_factor = (self.normalization * self.def.base_amplitude) as f32;
        let mut stack = NoiseStack::default();
        stack.add_stack(first, 1.0, value_factor);
        stack.add_stack(second, INPUT_FACTOR, value_factor);
        stack
    }

    pub fn create_legacy_nether_exact(&self, random: &mut LegacyRandom) -> NoiseStackExact {
        let ones = vec![1.0; self.def.octave_count as usize];
        let amplitudes = if self.def.amplitudes.is_empty() {
            &ones
        } else {
            self.def.amplitudes
        };
        let first = legacy_fbm_exact(random, self.def.first_octave, amplitudes);
        let second = legacy_fbm_exact(random, self.def.first_octave, amplitudes);
        let value_factor = self.normalization * self.def.base_amplitude;
        let mut stack = NoiseStackExact::default();
        stack.add_stack(first, 1.0, value_factor);
        stack.add_stack(second, INPUT_FACTOR, value_factor);
        stack
    }
}

pub fn parity_base_amplitude(first_octave: i32, octave_count: i32) -> f64 {
    parity_amplitude(first_octave, octave_count, &[])
}

pub fn parity_amplitude(first_octave: i32, octave_count: i32, amplitudes: &'static [f64]) -> f64 {
    let unit = NoiseDef {
        name: "parity",
        first_octave,
        base_amplitude: 1.0,
        octave_count,
        normalize: Normalization::Enabled,
        amplitudes,
    };
    let octaves = build_octaves(&unit);
    let target_amplitude = kahan_sum(octaves.iter().map(|octave| octave.amplitude.abs()));
    let normalization = normalization_factor(target_amplitude, &octaves);
    if normalization == 0.0 {
        return 1.0;
    }
    parity_normalization(&unit) / normalization
}

fn build_octaves(def: &NoiseDef) -> Vec<OctaveInfo> {
    let count = def.octave_count;
    let mut frequency = pow2(def.first_octave);
    let mut amplitude = match def.normalize {
        Normalization::Disabled => def.base_amplitude,
        _ => def.base_amplitude * (pow2(count - 1) / (pow2(count) - 1.0)),
    };
    let mut octaves = Vec::new();
    for index in 0..count {
        let modifier = def.amplitudes.get(index as usize).copied().unwrap_or(1.0);
        if modifier != 0.0 {
            octaves.push(OctaveInfo {
                index: def.first_octave + index,
                frequency,
                amplitude: amplitude * modifier,
            });
        }
        frequency *= 2.0;
        amplitude *= 0.5;
    }
    octaves
}

fn parity_normalization(def: &NoiseDef) -> f64 {
    let modifier = |index: i32| def.amplitudes.get(index as usize).copied().unwrap_or(1.0);
    let used: Vec<i32> = (0..def.octave_count).filter(|&index| modifier(index) != 0.0).collect();
    let min = used.first().copied().unwrap_or(i32::MAX);
    let max = used.last().copied().unwrap_or(i32::MIN);
    let span = max.wrapping_sub(min);
    let expected_deviation = 0.1 * (1.0 + 1.0 / f64::from(span.wrapping_add(1)));
    def.base_amplitude * 0.5 * TARGET_DEVIATION / expected_deviation
}

fn normalization_factor(target_amplitude: f64, octaves: &[OctaveInfo]) -> f64 {
    let mut variance = 0.0f64;
    for octave in octaves {
        let deviation = PERLIN_DEVIATION * octave.amplitude.abs();
        variance += deviation * deviation;
    }
    let deviation = variance.sqrt();
    if deviation == 0.0 {
        return 0.0;
    }
    let sum_deviation = deviation * 2.0f64.sqrt();
    target_amplitude * TARGET_DEVIATION / sum_deviation
}

fn legacy_levels(random: &mut LegacyRandom, first_octave: i32, amplitudes: &[f64]) -> Vec<Option<GradientNoise>> {
    let octaves = amplitudes.len() as i32;
    let zero_octave_index = -first_octave;
    let mut levels: Vec<Option<GradientNoise>> = vec![None; amplitudes.len()];
    let zero_octave = GradientNoise::new(random);
    if (0..octaves).contains(&zero_octave_index) && amplitudes[zero_octave_index as usize] != 0.0 {
        levels[zero_octave_index as usize] = Some(zero_octave);
    }
    for index in (0..zero_octave_index).rev() {
        if index < octaves && amplitudes[index as usize] != 0.0 {
            levels[index as usize] = Some(GradientNoise::new(random));
        } else {
            random.consume_count(SKIPPED_OCTAVE_DRAWS);
        }
    }
    assert!(
        levels.iter().filter(|level| level.is_some()).count()
            == amplitudes.iter().filter(|&&amplitude| amplitude != 0.0).count(),
        "Failed to create correct number of noise levels for given non-zero amplitudes"
    );
    assert!(
        zero_octave_index >= octaves - 1,
        "Positive octaves are temporarily disabled"
    );
    levels
}

fn legacy_fbm(random: &mut LegacyRandom, first_octave: i32, amplitudes: &[f64]) -> NoiseStack {
    let octaves = amplitudes.len() as i32;
    let levels = legacy_levels(random, first_octave, amplitudes);
    let mut factor = pow2(first_octave);
    let mut value_factor = pow2(octaves - 1) / (pow2(octaves) - 1.0);
    let mut stack = NoiseStack::default();
    for (level, amplitude) in levels.into_iter().zip(amplitudes) {
        if let Some(noise) = level {
            stack.add(noise, factor, (value_factor * amplitude) as f32);
        }
        factor *= 2.0;
        value_factor /= 2.0;
    }
    stack
}

fn legacy_fbm_exact(random: &mut LegacyRandom, first_octave: i32, amplitudes: &[f64]) -> NoiseStackExact {
    let octaves = amplitudes.len() as i32;
    let levels = legacy_levels(random, first_octave, amplitudes);
    let mut factor = pow2(first_octave);
    let mut value_factor = pow2(octaves - 1) / (pow2(octaves) - 1.0);
    let mut stack = NoiseStackExact::default();
    for (level, amplitude) in levels.into_iter().zip(amplitudes) {
        if let Some(noise) = level {
            stack.add(noise, factor, value_factor * amplitude);
        }
        factor *= 2.0;
        value_factor /= 2.0;
    }
    stack
}
