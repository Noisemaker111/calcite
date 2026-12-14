use crate::noise::gradient::GradientNoise;
use crate::noise::volume::{NoiseScratch, VolumePoints};

#[derive(Clone, Debug)]
pub struct Layer {
    pub noise: GradientNoise,
    pub frequency: f64,
    pub amplitude: f32,
    pub smear: Option<f64>,
}

impl Layer {
    fn get(&self, x: f64, y: f64, z: f64) -> f32 {
        match self.smear {
            None => self.noise.perlin(x, y, z),
            Some(fudge) => self.noise.smeared(x, y, z, fudge),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct NoiseStack {
    pub layers: Vec<Layer>,
}

impl NoiseStack {
    pub fn add(&mut self, noise: GradientNoise, frequency: f64, amplitude: f32) {
        self.layers.push(Layer {
            noise,
            frequency,
            amplitude,
            smear: None,
        });
    }

    pub fn add_stack(&mut self, stack: NoiseStack, frequency: f64, amplitude: f32) {
        for layer in stack.layers {
            self.layers.push(Layer {
                frequency: layer.frequency * frequency,
                amplitude: layer.amplitude * amplitude,
                ..layer
            });
        }
    }

    pub fn get(&self, x: f64, y: f64, z: f64) -> f32 {
        let mut value = 0.0f32;
        for layer in &self.layers {
            let frequency = layer.frequency;
            value += layer.amplitude * layer.get(x * frequency, y * frequency, z * frequency);
        }
        value
    }

    pub fn add_to_volume(
        &self,
        out: &mut [f32],
        points: &VolumePoints,
        [xz_scale, y_scale]: [f64; 2],
        amplitude: f32,
        scratch: &mut NoiseScratch,
    ) {
        for layer in &self.layers {
            let frequency = layer.frequency;
            let scale = [xz_scale * frequency, y_scale * frequency];
            let layer_amplitude = amplitude * layer.amplitude;
            match layer.smear {
                None => layer.noise.add_perlin_volume(out, points, scale, layer_amplitude, scratch),
                Some(fudge) => layer.noise.add_smeared_volume(out, points, scale, layer_amplitude, fudge, scratch),
            }
        }
    }
}

/// Exact-mode twin of NoiseStack: same layers and accumulation order, f64 amplitudes
/// and leaf values (the f32 path mirrors 26.4's float Java; this mirrors 1.21.1's double).
#[derive(Clone, Debug)]
pub struct LayerExact {
    pub noise: GradientNoise,
    pub frequency: f64,
    pub amplitude: f64,
    pub smear: Option<f64>,
}

impl LayerExact {
    fn get(&self, x: f64, y: f64, z: f64) -> f64 {
        match self.smear {
            None => self.noise.perlin_f64(x, y, z),
            Some(fudge) => self.noise.smeared_f64(x, y, z, fudge),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct NoiseStackExact {
    pub layers: Vec<LayerExact>,
}

impl NoiseStackExact {
    pub fn add(&mut self, noise: GradientNoise, frequency: f64, amplitude: f64) {
        self.layers.push(LayerExact { noise, frequency, amplitude, smear: None });
    }

    pub fn add_stack(&mut self, stack: NoiseStackExact, frequency: f64, amplitude: f64) {
        for layer in stack.layers {
            self.layers.push(LayerExact {
                frequency: layer.frequency * frequency,
                amplitude: layer.amplitude * amplitude,
                ..layer
            });
        }
    }

    pub fn get(&self, x: f64, y: f64, z: f64) -> f64 {
        let mut value = 0.0f64;
        for layer in &self.layers {
            let frequency = layer.frequency;
            value += layer.amplitude * layer.get(x * frequency, y * frequency, z * frequency);
        }
        value
    }
}
