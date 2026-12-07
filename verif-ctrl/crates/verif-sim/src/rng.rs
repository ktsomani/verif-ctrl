//! Deterministic splitmix64 RNG. Every benchmark draw comes from this
//! generator so a seed fully specifies the episode ensemble.

#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0xD1B54A32D192ED03 } else { seed },
        }
    }

    pub fn u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn f64(&mut self) -> f64 {
        let x = self.u64() >> 11;
        (x as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn normal(&mut self) -> f64 {
        let u1 = self.f64().clamp(1e-12, 1.0 - 1e-16);
        let u2 = self.f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Gamma(shape, scale=1). Marsaglia–Tsang for shape ≥ 1.
    pub fn gamma(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let u = self.f64().clamp(1e-12, 1.0);
            return self.gamma(shape + 1.0) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = (1.0 / (9.0 * d)).sqrt();
        loop {
            let x = self.normal();
            let v0 = 1.0 + c * x;
            if v0 <= 0.0 {
                continue;
            }
            let v = v0 * v0 * v0;
            let u = self.f64();
            if u < 1.0 - 0.0331 * (x * x) * (x * x) {
                return d * v;
            }
            if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    pub fn beta(&mut self, alpha: f64, beta: f64) -> f64 {
        let x = self.gamma(alpha.max(1e-6));
        let y = self.gamma(beta.max(1e-6));
        let s = x + y;
        if s <= 0.0 {
            0.5
        } else {
            x / s
        }
    }

    pub fn categorical(&mut self, weights: &[f64]) -> usize {
        let mut z = 0.0;
        for w in weights {
            z += *w;
        }
        if z <= 0.0 {
            return 0;
        }
        let mut t = self.f64() * z;
        for (i, w) in weights.iter().enumerate() {
            t -= *w;
            if t <= 0.0 {
                return i;
            }
        }
        weights.len() - 1
    }
}

pub fn mix_seed(base: u64, stream: u64, index: u64) -> u64 {
    let mut x = base
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(stream.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(index.wrapping_mul(0x94D0_49BB_1331_11EB));
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x |= 1;
    x
}
