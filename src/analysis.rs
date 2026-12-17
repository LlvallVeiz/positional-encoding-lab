//! Measured comparisons of the three schemes.
//!
//! The module doc-comments state the exact identities; this module turns
//! them into numbers: how large the relative-shift error actually is in
//! floating point, how the dot product between two positions behaves as
//! their distance grows, and what each scheme does past the length it was
//! designed or trained for. Everything is deterministic (seeded RNG), so
//! the tables in the README reproduce exactly.

use crate::learned::LearnedEmbedding;
use crate::rng::Rng;
use crate::rope::Rope;
use crate::sinusoidal::Sinusoidal;
use crate::vector::{cosine_similarity, dot, max_abs_diff, norm};

/// One row of the distance-decay table.
#[derive(Debug, Clone)]
pub struct DecayRow {
    /// Distance between the two positions.
    pub delta: usize,
    /// Normalised sinusoidal dot product `PE(0)·PE(delta) / ‖PE‖²`, in
    /// `[-1, 1]`. Exact, from the closed form.
    pub sinusoidal: f64,
    /// Mean RoPE score `(R_0 q)·(R_delta q)` over random unit vectors `q`
    /// (query equal to key, the most favourable case for a large score).
    pub rope_mean: f64,
    /// Mean absolute RoPE score over the same trials. This is the quantity
    /// Su et al.'s long-term-decay argument is about: individual scores
    /// oscillate in sign, so the mean alone would hide the magnitude.
    pub rope_mean_abs: f64,
    /// Largest absolute RoPE score seen in the trials.
    pub rope_max_abs: f64,
}

/// Dot-product behaviour versus distance for sinusoidal and RoPE encodings
/// of width `d_model`, averaging RoPE over `trials` random unit vectors.
pub fn decay_table(d_model: usize, deltas: &[usize], trials: usize, seed: u64) -> Vec<DecayRow> {
    let sinusoidal = Sinusoidal::new(d_model);
    let rope = Rope::new(d_model);
    let pe_norm_sq = norm(&sinusoidal.encoding(0)).powi(2);

    // Draw the trial vectors once so every delta is judged on the same set.
    let mut rng = Rng::new(seed);
    let vectors: Vec<Vec<f64>> = (0..trials).map(|_| rng.unit_vector(d_model)).collect();

    deltas
        .iter()
        .map(|&delta| {
            let mut sum = 0.0;
            let mut sum_abs = 0.0;
            let mut max_abs = 0.0_f64;
            for q in &vectors {
                let score = rope.score_relative(q, q, delta as i64);
                sum += score;
                sum_abs += score.abs();
                max_abs = max_abs.max(score.abs());
            }
            DecayRow {
                delta,
                sinusoidal: sinusoidal.dot_closed_form(delta as i64) / pe_norm_sq,
                rope_mean: sum / trials as f64,
                rope_mean_abs: sum_abs / trials as f64,
                rope_max_abs: max_abs,
            }
        })
        .collect()
}

/// Largest floating-point error of the two relative-shift identities over
/// a sweep of positions and shifts:
///
/// * sinusoidal: `rotate(PE(pos), shift)` vs `PE(pos + shift)`;
/// * RoPE: `score(q, k, m, n)` vs `score_relative(q, k, n − m)`.
///
/// Both should sit at rounding-error scale (~1e-15), confirming the
/// identities hold as implemented, not just on paper.
pub fn relative_shift_errors(d_model: usize, seed: u64) -> (f64, f64) {
    let sinusoidal = Sinusoidal::new(d_model);
    let mut sinusoidal_error = 0.0_f64;
    for pos in [0, 1, 7, 64, 511, 4096] {
        for shift in [1, 3, 17, 128, 1000] {
            let rotated = sinusoidal.shifted(pos, shift);
            let direct = sinusoidal.encoding(pos + shift);
            sinusoidal_error = sinusoidal_error.max(max_abs_diff(&rotated, &direct));
        }
    }

    let rope = Rope::new(d_model);
    let mut rng = Rng::new(seed);
    let mut rope_error = 0.0_f64;
    for _ in 0..64 {
        let q = rng.unit_vector(d_model);
        let k = rng.unit_vector(d_model);
        for (m, n) in [(0, 0), (10, 5), (5, 10), (1000, 999), (4096, 0)] {
            let absolute = rope.score(&q, &k, m, n);
            let relative = rope.score_relative(&q, &k, n as i64 - m as i64);
            rope_error = rope_error.max((absolute - relative).abs());
        }
    }
    (sinusoidal_error, rope_error)
}

/// What each scheme does at a position far beyond its design/training
/// length.
#[derive(Debug, Clone)]
pub struct ExtrapolationRow {
    pub pos: usize,
    /// `‖PE(pos)‖` for the sinusoidal encoding (constant by construction).
    pub sinusoidal_norm: f64,
    /// Highest cosine similarity between `PE(pos)` and any encoding inside
    /// the training range `0..train_len`. Close to 1 means the "new"
    /// position looks almost identical to a trained one.
    pub sinusoidal_nearest_train_cosine: f64,
    /// Whether the learned table has a row for this position.
    pub learned_defined: bool,
    /// `‖R_pos q‖` for a unit vector `q` (1 by construction).
    pub rope_norm: f64,
    /// RoPE self-score at this offset, averaged in absolute value over
    /// random unit vectors — how strongly a token still "sees" another
    /// token this far away.
    pub rope_mean_abs_self_score: f64,
}

/// Extrapolation diagnostics at each position in `positions`, for models
/// of width `d_model` whose learned table / training range is `train_len`.
pub fn extrapolation_table(
    d_model: usize,
    train_len: usize,
    positions: &[usize],
    trials: usize,
    seed: u64,
) -> Vec<ExtrapolationRow> {
    let sinusoidal = Sinusoidal::new(d_model);
    let learned = LearnedEmbedding::new(train_len, d_model, seed);
    let rope = Rope::new(d_model);
    let train_table = sinusoidal.table(train_len);

    let mut rng = Rng::new(seed.wrapping_add(1));
    let vectors: Vec<Vec<f64>> = (0..trials).map(|_| rng.unit_vector(d_model)).collect();

    positions
        .iter()
        .map(|&pos| {
            let pe = sinusoidal.encoding(pos);
            let nearest = train_table
                .iter()
                .map(|train_pe| cosine_similarity(&pe, train_pe))
                .fold(f64::NEG_INFINITY, f64::max);
            let mean_abs = vectors
                .iter()
                .map(|q| rope.score_relative(q, q, pos as i64).abs())
                .sum::<f64>()
                / trials as f64;
            ExtrapolationRow {
                pos,
                sinusoidal_norm: norm(&pe),
                sinusoidal_nearest_train_cosine: nearest,
                learned_defined: learned.lookup(pos).is_some(),
                rope_norm: norm(&rope.apply(&vectors[0], pos)),
                rope_mean_abs_self_score: mean_abs,
            }
        })
        .collect()
}

/// Sanity anchor used by the CLI: dot product of an encoding with itself
/// must equal its squared norm.
pub fn self_dot(d_model: usize, pos: usize) -> f64 {
    let pe = Sinusoidal::new(d_model).encoding(pos);
    dot(&pe, &pe)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decay_starts_at_one_and_falls() {
        let rows = decay_table(64, &[0, 1, 8, 64, 512], 256, 42);
        assert!((rows[0].sinusoidal - 1.0).abs() < 1e-12);
        assert!((rows[0].rope_mean_abs - 1.0).abs() < 1e-12);
        // By delta = 512 both schemes are far below their delta-0 value.
        assert!(rows[4].sinusoidal.abs() < 0.35, "{}", rows[4].sinusoidal);
        assert!(rows[4].rope_mean_abs < 0.35, "{}", rows[4].rope_mean_abs);
        // Short range stays strongly positive.
        assert!(rows[1].sinusoidal > 0.9);
        assert!(rows[1].rope_mean > 0.9);
    }

    #[test]
    fn relative_shift_identities_hold_to_rounding_error() {
        let (sinusoidal_error, rope_error) = relative_shift_errors(64, 42);
        assert!(sinusoidal_error < 1e-12, "{sinusoidal_error:e}");
        assert!(rope_error < 1e-12, "{rope_error:e}");
    }

    #[test]
    fn extrapolation_separates_defined_from_undefined() {
        let rows = extrapolation_table(64, 512, &[511, 512, 8192], 128, 42);
        assert!(rows[0].learned_defined);
        assert!(!rows[1].learned_defined);
        assert!(!rows[2].learned_defined);
        for row in &rows {
            assert!((row.sinusoidal_norm - 32f64.sqrt()).abs() < 1e-12);
            assert!((row.rope_norm - 1.0).abs() < 1e-12);
            assert!(row.sinusoidal_nearest_train_cosine <= 1.0);
        }
    }
}
