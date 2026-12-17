//! Rotary Position Embedding — RoPE (Su et al., 2021, RoFormer).
//!
//! RoPE does not add anything to the token embedding. Instead it *rotates*
//! each query and key vector pair-by-pair before the attention dot product:
//! pair `i` of the vector at position `m` is rotated by `m · theta_i`,
//! with the same frequency ladder `theta_i = base^(-2i / d)` as the
//! sinusoidal encoding.
//!
//! The point of the construction is one identity. Writing `R_m` for the
//! block-diagonal rotation at position `m`:
//!
//! ```text
//! (R_m q) · (R_n k) = qᵀ R_mᵀ R_n k = qᵀ R_(n−m) k
//! ```
//!
//! so the attention score depends on the positions **only through the
//! relative offset `n − m`**, even though each vector was encoded with its
//! absolute position. Su et al. derive this from the requirement that the
//! score be a function `g(q, k, m − n)` and show the 2-D rotation is the
//! solution; stacking pairs at different frequencies extends it to `d`
//! dimensions. Two further exact properties:
//!
//! * **Norm preservation.** Rotations are orthogonal, so `‖R_m q‖ = ‖q‖`:
//!   RoPE changes direction only, never magnitude.
//! * **Long-term decay (statistical, not exact).** Su et al. argue the
//!   score's upper bound decays as `|n − m|` grows, because the
//!   high-frequency pairs dephase. The analysis module measures how true
//!   that is in practice — including where it stops being true.
//!
//! RoPE is applied to queries and keys only, not values, in RoFormer and in
//! the decoder models that adopted it (GPT-NeoX, LLaMA and descendants).

/// Rotary embedding for one head width. `d_model` must be even, since the
/// vector is consumed in pairs.
#[derive(Debug, Clone)]
pub struct Rope {
    d_model: usize,
    base: f64,
}

impl Rope {
    /// The RoFormer configuration: `base = 10_000`.
    pub fn new(d_model: usize) -> Self {
        Self::with_base(d_model, 10_000.0)
    }

    /// Custom base. Larger bases (500_000 in LLaMA 3) slow the slowest pair
    /// down so long contexts stay distinguishable.
    ///
    /// # Panics
    /// If `d_model` is odd or below 2, or `base <= 1`.
    pub fn with_base(d_model: usize, base: f64) -> Self {
        assert!(
            d_model >= 2 && d_model.is_multiple_of(2),
            "RoPE needs an even d_model >= 2"
        );
        assert!(base > 1.0, "base must be greater than 1");
        Self { d_model, base }
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn base(&self) -> f64 {
        self.base
    }

    /// Angular frequency of pair `i`: `base^(-2i / d_model)`.
    pub fn theta(&self, pair: usize) -> f64 {
        self.base.powf(-2.0 * pair as f64 / self.d_model as f64)
    }

    /// Rotate `x` by the angles for absolute position `pos`.
    pub fn apply(&self, x: &[f64], pos: usize) -> Vec<f64> {
        self.rotate_by(x, pos as f64)
    }

    /// Rotate `x` pair-by-pair by `offset · theta_i`, where `offset` may be
    /// fractional or negative. Negative offsets are how the relative-score
    /// identity is expressed: `R_(n−m)` with `n < m` rotates backwards.
    pub fn rotate_by(&self, x: &[f64], offset: f64) -> Vec<f64> {
        assert_eq!(x.len(), self.d_model, "vector width mismatch");
        let mut out = vec![0.0; self.d_model];
        for pair in 0..self.d_model / 2 {
            let angle = offset * self.theta(pair);
            let (sin, cos) = angle.sin_cos();
            let (a, b) = (x[2 * pair], x[2 * pair + 1]);
            out[2 * pair] = a * cos - b * sin;
            out[2 * pair + 1] = a * sin + b * cos;
        }
        out
    }

    /// In-place version of [`Rope::apply`], the form used inside attention.
    pub fn apply_in_place(&self, x: &mut [f64], pos: usize) {
        let rotated = self.apply(x, pos);
        x.copy_from_slice(&rotated);
    }

    /// Attention score between query `q` at position `m` and key `k` at
    /// position `n`, computed the way a model computes it: rotate both by
    /// their absolute positions, then take the dot product.
    pub fn score(&self, q: &[f64], k: &[f64], m: usize, n: usize) -> f64 {
        crate::vector::dot(&self.apply(q, m), &self.apply(k, n))
    }

    /// The same score computed from the relative offset alone:
    /// `qᵀ R_(n−m) k`. The identity says this equals
    /// [`Rope::score`]`(q, k, m, n)` for every `m, n`.
    pub fn score_relative(&self, q: &[f64], k: &[f64], offset: i64) -> f64 {
        crate::vector::dot(q, &self.rotate_by(k, offset as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::vector::{max_abs_diff, norm};

    #[test]
    fn position_zero_is_the_identity() {
        let rope = Rope::new(8);
        let x = vec![1.0, -2.0, 3.0, 0.5, -1.0, 2.0, 0.25, -0.75];
        assert_eq!(rope.apply(&x, 0), x);
    }

    #[test]
    fn rotation_preserves_the_norm() {
        let rope = Rope::new(64);
        let mut rng = Rng::new(3);
        let x = rng.unit_vector(64);
        for pos in [1, 7, 128, 4096, 1_000_000] {
            assert!((norm(&rope.apply(&x, pos)) - 1.0).abs() < 1e-12, "pos={pos}");
        }
    }

    #[test]
    fn score_depends_only_on_the_relative_offset() {
        let rope = Rope::new(32);
        let mut rng = Rng::new(11);
        let q = rng.unit_vector(32);
        let k = rng.unit_vector(32);
        // Same offset (n - m = -5), wildly different absolute positions.
        let reference = rope.score(&q, &k, 10, 5);
        for (m, n) in [(11, 6), (100, 95), (5000, 4995), (5, 0)] {
            assert!((rope.score(&q, &k, m, n) - reference).abs() < 1e-12, "m={m} n={n}");
        }
        assert!((rope.score_relative(&q, &k, -5) - reference).abs() < 1e-12);
    }

    #[test]
    fn rotating_forward_then_back_recovers_the_vector() {
        let rope = Rope::new(16);
        let mut rng = Rng::new(5);
        let x = rng.unit_vector(16);
        let round_trip = rope.rotate_by(&rope.apply(&x, 123), -123.0);
        assert!(max_abs_diff(&round_trip, &x) < 1e-12);
    }

    #[test]
    fn first_pair_is_a_plain_2d_rotation() {
        // Pair 0 has theta = 1: rotating (1, 0) by position 1 gives
        // (cos 1, sin 1).
        let rope = Rope::new(4);
        let out = rope.apply(&[1.0, 0.0, 0.0, 0.0], 1);
        assert!((out[0] - 1f64.cos()).abs() < 1e-15);
        assert!((out[1] - 1f64.sin()).abs() < 1e-15);
    }
}
