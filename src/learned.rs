//! Learned absolute positional embeddings.
//!
//! The alternative Vaswani et al. (2017) tried alongside sinusoids, and the
//! scheme BERT (Devlin et al., 2019) and GPT-2 (Radford et al., 2019)
//! shipped: a trainable table with one row per position, added to the token
//! embedding. There is no formula — row `pos` is whatever gradient descent
//! made it during training.
//!
//! That buys flexibility inside the trained length and a hard wall outside
//! it: the table has exactly `max_len` rows, so position `max_len` has no
//! embedding at all. [`LearnedEmbedding::lookup`] returns `None` there
//! instead of inventing a value, which is the honest version of what a real
//! model does (error, truncate, or silently reuse a row — all of which are
//! length-extrapolation failures in different costumes).
//!
//! To show the table really is learnable rather than decorative, this module
//! includes a tiny gradient-descent fit: train the rows to reproduce a
//! target table (the CLI uses sinusoidal encodings as the target, which
//! also demonstrates that a learned table *can* represent the sinusoidal
//! solution inside its length — the interesting question is only what
//! happens outside it).

use crate::rng::Rng;

/// A trainable `max_len × d_model` positional embedding table.
#[derive(Debug, Clone)]
pub struct LearnedEmbedding {
    table: Vec<Vec<f64>>,
    d_model: usize,
}

impl LearnedEmbedding {
    /// Randomly initialised table, entries ~ `N(0, 1/d_model)` — the same
    /// `1/sqrt(d)` scale used for token embeddings, so position and token
    /// signals start at comparable magnitude.
    ///
    /// # Panics
    /// If `max_len` or `d_model` is zero.
    pub fn new(max_len: usize, d_model: usize, seed: u64) -> Self {
        assert!(max_len > 0, "max_len must be positive");
        assert!(d_model > 0, "d_model must be positive");
        let mut rng = Rng::new(seed);
        let scale = 1.0 / (d_model as f64).sqrt();
        let table = (0..max_len)
            .map(|_| (0..d_model).map(|_| rng.next_normal() * scale).collect())
            .collect();
        Self { table, d_model }
    }

    /// Build from an existing table (e.g. loaded weights). All rows must
    /// share the same non-zero width.
    pub fn from_table(table: Vec<Vec<f64>>) -> Self {
        assert!(!table.is_empty(), "table must have at least one row");
        let d_model = table[0].len();
        assert!(d_model > 0, "rows must be non-empty");
        assert!(
            table.iter().all(|row| row.len() == d_model),
            "all rows must have the same width"
        );
        Self { table, d_model }
    }

    /// Number of positions the table can represent.
    pub fn max_len(&self) -> usize {
        self.table.len()
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// Trainable parameter count: `max_len · d_model`. For scale, BERT-base
    /// spends `512 · 768 = 393_216` parameters here; a sinusoidal encoding
    /// spends zero.
    pub fn parameter_count(&self) -> usize {
        self.max_len() * self.d_model
    }

    /// The embedding row for `pos`, or `None` past the trained length.
    pub fn lookup(&self, pos: usize) -> Option<&[f64]> {
        self.table.get(pos).map(Vec::as_slice)
    }

    /// `embedding + table[pos]`, or `None` past the trained length.
    pub fn add_to(&self, embedding: &[f64], pos: usize) -> Option<Vec<f64>> {
        self.lookup(pos)
            .map(|row| crate::vector::add(embedding, row))
    }

    /// One gradient step of row `pos` toward `target` under squared error.
    /// Returns the row's mean squared error *before* the step.
    ///
    /// The gradient of `mean((row − target)²)` is `2(row − target)/d`;
    /// the `2/d` factor is folded into the effective learning rate here, so
    /// `lr` is the fraction of the remaining error removed per step and
    /// `lr = 1` would jump straight onto the target.
    pub fn train_step(&mut self, pos: usize, target: &[f64], lr: f64) -> f64 {
        assert_eq!(target.len(), self.d_model, "target width mismatch");
        let row = &mut self.table[pos];
        let loss = crate::vector::mean_squared_error(row, target);
        for (value, goal) in row.iter_mut().zip(target) {
            *value += lr * (goal - *value);
        }
        loss
    }

    /// Fit every row to `targets` (one target per position, at most
    /// `max_len` of them) for `epochs` full passes. Returns the mean loss
    /// across rows at the start of each epoch, plus the final loss, so the
    /// returned vector has `epochs + 1` entries.
    pub fn fit(&mut self, targets: &[Vec<f64>], epochs: usize, lr: f64) -> Vec<f64> {
        assert!(
            targets.len() <= self.max_len(),
            "more targets than the table has rows"
        );
        let mut history = Vec::with_capacity(epochs + 1);
        for _ in 0..epochs {
            let total: f64 = targets
                .iter()
                .enumerate()
                .map(|(pos, target)| self.train_step(pos, target, lr))
                .sum();
            history.push(total / targets.len() as f64);
        }
        let final_loss: f64 = targets
            .iter()
            .enumerate()
            .map(|(pos, target)| {
                crate::vector::mean_squared_error(&self.table[pos], target)
            })
            .sum::<f64>()
            / targets.len() as f64;
        history.push(final_loss);
        history
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinusoidal::Sinusoidal;

    #[test]
    fn lookup_stops_at_max_len() {
        let emb = LearnedEmbedding::new(16, 8, 42);
        assert!(emb.lookup(0).is_some());
        assert!(emb.lookup(15).is_some());
        assert!(emb.lookup(16).is_none());
        assert!(emb.lookup(10_000).is_none());
        assert_eq!(emb.parameter_count(), 128);
    }

    #[test]
    fn initialisation_is_deterministic_and_small() {
        let a = LearnedEmbedding::new(32, 64, 7);
        let b = LearnedEmbedding::new(32, 64, 7);
        assert_eq!(a.lookup(3), b.lookup(3));
        let mean_square: f64 = (0..32)
            .flat_map(|pos| a.lookup(pos).unwrap().iter())
            .map(|x| x * x)
            .sum::<f64>()
            / (32 * 64) as f64;
        // Expected variance is 1/d = 1/64 ≈ 0.0156.
        assert!(mean_square > 0.010 && mean_square < 0.022, "{mean_square}");
    }

    #[test]
    fn gradient_descent_fits_sinusoidal_targets() {
        let targets = Sinusoidal::new(32).table(64);
        let mut emb = LearnedEmbedding::new(64, 32, 42);
        let history = emb.fit(&targets, 60, 0.2);
        assert_eq!(history.len(), 61);
        assert!(history[0] > 0.1, "initial loss {}", history[0]);
        assert!(*history.last().unwrap() < 1e-9, "final loss {:?}", history.last());
        // Each epoch multiplies the error by (1 - lr), so loss must fall
        // monotonically for this convex per-row problem.
        assert!(history.windows(2).all(|w| w[1] < w[0]));
    }

    #[test]
    fn add_to_returns_none_past_the_wall() {
        let emb = LearnedEmbedding::new(4, 3, 1);
        assert!(emb.add_to(&[1.0, 1.0, 1.0], 3).is_some());
        assert!(emb.add_to(&[1.0, 1.0, 1.0], 4).is_none());
    }
}
