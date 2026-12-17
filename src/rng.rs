//! Deterministic pseudo-random numbers, std-only.
//!
//! Learned-embedding initialisation and the random query/key vectors in the
//! decay analysis must reproduce exactly on every machine, so the lab ships
//! its own tiny generator instead of depending on an external crate or on
//! operating-system entropy. This is a xorshift64* generator (Marsaglia,
//! 2003); it is fine for initialisation and Monte-Carlo diagnostics and is
//! **not** suitable for cryptography.

/// Xorshift64* generator with a Box–Muller transform for normal samples.
pub struct Rng {
    state: u64,
    spare_normal: Option<f64>,
}

impl Rng {
    /// Create a generator from `seed`. Seed `0` is remapped, because zero is
    /// a fixed point of the xorshift recurrence.
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
            spare_normal: None,
        }
    }

    /// Next raw 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform sample in `[0, 1)` built from the top 53 bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Standard-normal sample via Box–Muller (the second value of each pair
    /// is cached for the next call).
    pub fn next_normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        // Guard against log(0).
        let u1 = self.next_f64().max(f64::MIN_POSITIVE);
        let u2 = self.next_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        self.spare_normal = Some(radius * angle.sin());
        radius * angle.cos()
    }

    /// A random unit vector in `dim` dimensions (normal samples normalised;
    /// this gives a uniform direction on the sphere).
    pub fn unit_vector(&mut self, dim: usize) -> Vec<f64> {
        let v: Vec<f64> = (0..dim).map(|_| self.next_normal()).collect();
        let n = crate::vector::norm(&v);
        v.iter().map(|x| x / n).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_reproduces_the_same_stream() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn uniforms_stay_in_range_and_normals_are_centred() {
        let mut rng = Rng::new(7);
        let n = 20_000;
        let mut mean = 0.0;
        for _ in 0..n {
            let u = rng.next_f64();
            assert!((0.0..1.0).contains(&u));
            mean += rng.next_normal();
        }
        assert!((mean / n as f64).abs() < 0.03);
    }

    #[test]
    fn unit_vectors_have_unit_norm() {
        let mut rng = Rng::new(1);
        let v = rng.unit_vector(16);
        assert!((crate::vector::norm(&v) - 1.0).abs() < 1e-12);
    }
}
