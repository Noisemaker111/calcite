use calcite_random::{
    LegacyPositionalRandomFactory, LegacyRandom, PositionalRandomFactory, RandomSource,
    XoroshiroPositionalRandomFactory, XoroshiroRandom,
};

use crate::definition::noises;
use crate::noise::{BLENDED_NOISE_SEED, BlendedNoise, FbmSet, FbmSetExact, NoiseStack, NoiseStackExact, NormalNoise, SimplexNoise};

const TEMPERATURE_NETHER: &str = "minecraft:nether/temperature";
const VEGETATION_NETHER: &str = "minecraft:nether/vegetation";
const END_ISLAND_SKIPPED_DRAWS: i32 = 17292;

#[derive(Clone, Copy, Debug)]
pub enum Positional {
    Xoroshiro(XoroshiroPositionalRandomFactory),
    Legacy(LegacyPositionalRandomFactory),
}

pub enum AnyRandom {
    Xoroshiro(XoroshiroRandom),
    Legacy(LegacyRandom),
}

macro_rules! dispatch {
    ($value:expr, $random:ident => $body:expr) => {
        match $value {
            AnyRandom::Xoroshiro($random) => $body,
            AnyRandom::Legacy($random) => $body,
        }
    };
}

impl RandomSource for AnyRandom {
    type Positional = Positional;

    fn fork(&mut self) -> AnyRandom {
        match self {
            AnyRandom::Xoroshiro(random) => AnyRandom::Xoroshiro(random.fork()),
            AnyRandom::Legacy(random) => AnyRandom::Legacy(random.fork()),
        }
    }

    fn fork_positional(&mut self) -> Positional {
        match self {
            AnyRandom::Xoroshiro(random) => Positional::Xoroshiro(random.fork_positional()),
            AnyRandom::Legacy(random) => Positional::Legacy(random.fork_positional()),
        }
    }

    fn set_seed(&mut self, seed: i64) {
        dispatch!(self, random => random.set_seed(seed))
    }

    fn next_int(&mut self) -> i32 {
        dispatch!(self, random => random.next_int())
    }

    fn next_int_bounded(&mut self, bound: i32) -> i32 {
        dispatch!(self, random => random.next_int_bounded(bound))
    }

    fn next_long(&mut self) -> i64 {
        dispatch!(self, random => random.next_long())
    }

    fn next_boolean(&mut self) -> bool {
        dispatch!(self, random => random.next_boolean())
    }

    fn next_float(&mut self) -> f32 {
        dispatch!(self, random => random.next_float())
    }

    fn next_double(&mut self) -> f64 {
        dispatch!(self, random => random.next_double())
    }

    fn next_gaussian(&mut self) -> f64 {
        dispatch!(self, random => random.next_gaussian())
    }
}

impl PositionalRandomFactory for Positional {
    type Random = AnyRandom;

    fn at(&self, x: i32, y: i32, z: i32) -> AnyRandom {
        match self {
            Positional::Xoroshiro(factory) => AnyRandom::Xoroshiro(factory.at(x, y, z)),
            Positional::Legacy(factory) => AnyRandom::Legacy(factory.at(x, y, z)),
        }
    }

    fn from_hash_of(&self, name: &str) -> AnyRandom {
        match self {
            Positional::Xoroshiro(factory) => AnyRandom::Xoroshiro(factory.from_hash_of(name)),
            Positional::Legacy(factory) => AnyRandom::Legacy(factory.from_hash_of(name)),
        }
    }

    fn from_seed(&self, seed: i64) -> AnyRandom {
        match self {
            Positional::Xoroshiro(factory) => AnyRandom::Xoroshiro(factory.from_seed(seed)),
            Positional::Legacy(factory) => AnyRandom::Legacy(factory.from_seed(seed)),
        }
    }
}

pub struct Seeding {
    seed: i64,
    legacy: bool,
    positional: Positional,
}

impl Seeding {
    pub fn new(seed: i64, legacy: bool) -> Seeding {
        let positional = if legacy {
            Positional::Legacy(LegacyRandom::new(seed).fork_positional())
        } else {
            Positional::Xoroshiro(XoroshiroRandom::new(seed).fork_positional())
        };
        Seeding {
            seed,
            legacy,
            positional,
        }
    }

    pub fn noise(&self, index: u16) -> NoiseStack {
        let def = &noises()[index as usize];
        match def.name {
            TEMPERATURE_NETHER => NormalNoise::new(def).create_legacy_nether(&mut LegacyRandom::new(self.seed)),
            VEGETATION_NETHER => {
                NormalNoise::new(def).create_legacy_nether(&mut LegacyRandom::new(self.seed.wrapping_add(1)))
            }
            _ => self.named_noise(index),
        }
    }

    pub fn named_noise(&self, index: u16) -> NoiseStack {
        let def = &noises()[index as usize];
        NormalNoise::new(def).create(&mut self.positional.from_hash_of(def.name))
    }

    pub fn noise_exact(&self, index: u16) -> NoiseStackExact {
        let def = &noises()[index as usize];
        match def.name {
            TEMPERATURE_NETHER => NormalNoise::new(def).create_legacy_nether_exact(&mut LegacyRandom::new(self.seed)),
            VEGETATION_NETHER => {
                NormalNoise::new(def).create_legacy_nether_exact(&mut LegacyRandom::new(self.seed.wrapping_add(1)))
            }
            _ => NormalNoise::new(def).create_exact(&mut self.positional.from_hash_of(def.name)),
        }
    }

    pub fn positional(&self) -> Positional {
        self.positional
    }

    pub fn blended(&self, noise: &BlendedNoise) -> FbmSet {
        if self.legacy {
            return noise.create(&mut LegacyRandom::new(self.seed));
        }
        noise.create(&mut self.positional.from_hash_of(BLENDED_NOISE_SEED))
    }

    pub fn blended_exact(&self, noise: &BlendedNoise) -> FbmSetExact {
        if self.legacy {
            return noise.create_exact(&mut LegacyRandom::new(self.seed));
        }
        noise.create_exact(&mut self.positional.from_hash_of(BLENDED_NOISE_SEED))
    }

    pub fn random_factory(&self, name: &str) -> Positional {
        self.positional.from_hash_of(name).fork_positional()
    }

    pub fn end_islands(&self) -> SimplexNoise {
        let mut random = LegacyRandom::new(self.seed);
        random.consume_count(END_ISLAND_SKIPPED_DRAWS);
        SimplexNoise::without_offset(&mut random)
    }
}
