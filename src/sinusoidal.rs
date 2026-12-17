//! Sinusoidal absolute positional encoding (Vaswani et al., 2017, §3.5).
//!
//! For position `pos` and dimension pair `i`:
//!
//! ```text
//! PE(pos, 2i)   = sin(pos / base^(2i / d_model))
//! PE(pos, 2i+1) = cos(pos / base^(2i / d_model))
//! ```
//!
//! with `base = 10_000` in the original paper. Each pair therefore rotates
//! at its own angular frequency `theta_i = base^(-2i / d_model)`: the first
//! pair completes a full turn every `2π ≈ 6.28` positions, the last pair of
//! a `d_model = 512` model needs roughly `2π · 10_000 ≈ 62_832` positions.
//! That spread of wavelengths is the whole design — nearby positions differ
//! in the fast pairs, distant positions in the slow pairs.
//!
//! Two exact properties fall out of the formula and are verified in the
//! tests and the analysis module:
//!
//! * **Relative shift is a rotation.** `PE(pos + k)` is obtained from
//!   `PE(pos)` by rotating each pair by `k · theta_i`, a linear map that
//!   depends only on `k`, not on `pos`. This is the property Vaswani et al.
//!   cite as motivation for choosing sinusoids.
//! * **The dot product depends only on the offset.**
//!   `PE(m) · PE(n) = Σ_i cos((m − n) · theta_i)`, because each pair
//!   contributes `sin(mθ)sin(nθ) + cos(mθ)cos(nθ) = cos((m−n)θ)`.
//!
//! The encoding is a pure function of `pos`, so it is *defined* at any
//! length. Whether a trained model *generalises* to positions it never saw
//! is a separate question, discussed in `docs/RESEARCH.md`.

/// Sinusoidal positional encoding for one model width.
#[derive(Debug, Clone)]
pub struct Sinusoidal {
    d_model: usize,
    base: f64,
}

impl Sinusoidal {
    /// The paper's configuration: `base = 10_000`.
    pub fn new(d_model: usize) -> Self {
        Self::with_base(d_model, 10_000.0)
    }

    /// Custom base (larger base ⇒ slower slowest pair ⇒ longer wavelengths).
    ///
    /// # Panics
    /// If `d_model < 2` or `base <= 1`.
    pub fn with_base(d_model: usize, base: f64) -> Self {
        assert!(d_model >= 2, "d_model must be at least 2");
        assert!(base > 1.0, "base must be greater than 1");
        Self { d_model, base }
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn base(&self) -> f64 {
        self.base
    }

    /// Angular frequency of pair `i`: `base^(-2i / d_model)` radians per
    /// position.
    pub fn theta(&self, pair: usize) -> f64 {
        self.base.powf(-2.0 * pair as f64 / self.d_model as f64)
    }

    /// Wavelength of pair `i` in positions: `2π / theta_i`.
    pub fn wavelength(&self, pair: usize) -> f64 {
        std::f64::consts::TAU / self.theta(pair)
    }

    /// Number of `(sin, cos)` pairs, rounding up for odd `d_model` (the last
    /// dimension of an odd-width model is a lone sine, as in several
    /// reference implementations).
    pub fn pairs(&self) -> usize {
        self.d_model.div_ceil(2)
    }

    /// The encoding vector for one position.
    pub fn encoding(&self, pos: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.d_model];
        for pair in 0..self.pairs() {
            let angle = pos as f64 * self.theta(pair);
            out[2 * pair] = angle.sin();
            if 2 * pair + 1 < self.d_model {
                out[2 * pair + 1] = angle.cos();
            }
        }
        out
    }

    /// Encodings for positions `0..len`, row per position.
    pub fn table(&self, len: usize) -> Vec<Vec<f64>> {
        (0..len).map(|pos| self.encoding(pos)).collect()
    }

    /// `embedding + PE(pos)`, the input a Transformer layer actually sees.
    pub fn add_to(&self, embedding: &[f64], pos: usize) -> Vec<f64> {
        crate::vector::add(embedding, &self.encoding(pos))
    }

    /// Closed-form dot product `PE(m) · PE(n)` from the offset alone.
    ///
    /// Exact for even `d_model`. For odd `d_model` the unpaired final sine
    /// contributes `sin(mθ)sin(nθ)`, which is *not* a function of the offset
    /// only, so this returns the paired part; use
    /// [`crate::vector::dot`] on real encodings if you need the odd case.
    pub fn dot_closed_form(&self, offset: i64) -> f64 {
        (0..self.d_model / 2)
            .map(|pair| (offset as f64 * self.theta(pair)).cos())
            .sum()
    }

    /// `PE(pos)` rotated pair-by-pair by `shift · theta_i`. By the
    /// angle-addition formulas this must equal `PE(pos + shift)` exactly
    /// (up to floating-point error) — the relative-shift property.
    pub fn shifted(&self, pos: usize, shift: usize) -> Vec<f64> {
        let pe = self.encoding(pos);
        let mut out = vec![0.0; self.d_model];
        for pair in 0..self.pairs() {
            let angle = shift as f64 * self.theta(pair);
            let (sin, cos) = angle.sin_cos();
            let s = pe[2 * pair];
            if 2 * pair + 1 < self.d_model {
                let c = pe[2 * pair + 1];
                // sin(a+b) = sin a cos b + cos a sin b
                // cos(a+b) = cos a cos b − sin a sin b
                out[2 * pair] = s * cos + c * sin;
                out[2 * pair + 1] = c * cos - s * sin;
            } else {
                // Unpaired final sine of an odd width: sin(a+b) still needs
                // cos(a), recomputed here since it is not stored.
                let c = (pos as f64 * self.theta(pair)).cos();
                out[2 * pair] = s * cos + c * sin;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::{dot, max_abs_diff, norm};

    #[test]
    fn position_zero_is_sines_zero_cosines_one() {
        let pe = Sinusoidal::new(8).encoding(0);
        assert_eq!(pe, vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn first_pair_matches_hand_computed_values() {
        // Pair 0 has theta = 1, so PE(1)[0..2] = (sin 1, cos 1).
        let pe = Sinusoidal::new(8).encoding(1);
        assert!((pe[0] - 0.841_470_984_807_896_5).abs() < 1e-15);
        assert!((pe[1] - 0.540_302_305_868_139_7).abs() < 1e-15);
    }

    #[test]
    fn norm_is_sqrt_of_half_the_width() {
        // Each pair contributes sin² + cos² = 1.
        let enc = Sinusoidal::new(64);
        for pos in [0, 1, 17, 1_000, 100_000] {
            assert!((norm(&enc.encoding(pos)) - 32f64.sqrt()).abs() < 1e-12);
        }
    }

    #[test]
    fn relative_shift_is_a_rotation() {
        let enc = Sinusoidal::new(32);
        for (pos, shift) in [(0, 1), (5, 3), (100, 250), (999, 1)] {
            let rotated = enc.shifted(pos, shift);
            let direct = enc.encoding(pos + shift);
            assert!(max_abs_diff(&rotated, &direct) < 1e-12, "pos={pos} shift={shift}");
        }
    }

    #[test]
    fn dot_product_depends_only_on_the_offset() {
        let enc = Sinusoidal::new(64);
        for (m, n) in [(10usize, 3usize), (500, 493), (0, 7), (1234, 1227)] {
            let actual = dot(&enc.encoding(m), &enc.encoding(n));
            let closed = enc.dot_closed_form(m as i64 - n as i64);
            assert!((actual - closed).abs() < 1e-10, "m={m} n={n}");
        }
        // Same offset, different absolute positions ⇒ same dot product.
        let a = dot(&enc.encoding(10), &enc.encoding(3));
        let b = dot(&enc.encoding(10_010), &enc.encoding(10_003));
        assert!((a - b).abs() < 1e-9);
    }

    #[test]
    fn wavelengths_span_from_2pi_to_about_2pi_times_base() {
        let enc = Sinusoidal::new(512);
        assert!((enc.wavelength(0) - std::f64::consts::TAU).abs() < 1e-12);
        let last = enc.wavelength(255);
        assert!(last > 50_000.0 && last < 62_900.0, "last wavelength {last}");
    }
}
