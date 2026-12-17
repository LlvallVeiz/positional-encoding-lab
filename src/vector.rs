//! Small dense-vector helpers shared by every encoding in this lab.
//!
//! All functions assume equal-length inputs and panic otherwise; that is a
//! programming error, not a runtime condition callers should recover from.

/// Dot product `a · b`.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "dot: length mismatch");
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Euclidean (L2) norm.
pub fn norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Cosine similarity, in `[-1, 1]` for non-zero vectors.
///
/// Returns `0.0` when either vector is all zeros (the angle is undefined;
/// zero is the least surprising neutral value for a diagnostic table).
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "cosine_similarity: length mismatch");
    let denom = norm(a) * norm(b);
    if denom == 0.0 {
        0.0
    } else {
        dot(a, b) / denom
    }
}

/// Element-wise sum, the way an absolute positional encoding is added to a
/// token embedding: `x + PE(pos)`.
pub fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len(), "add: length mismatch");
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// Mean squared error between two equal-length vectors.
pub fn mean_squared_error(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "mean_squared_error: length mismatch");
    assert!(!a.is_empty(), "mean_squared_error: empty input");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        / a.len() as f64
}

/// Largest absolute element-wise difference; the error metric used by the
/// relative-shift invariance checks.
pub fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "max_abs_diff: length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_norm_and_cosine_agree_on_known_vectors() {
        let a = [3.0, 4.0];
        let b = [4.0, -3.0];
        assert_eq!(dot(&a, &b), 0.0);
        assert_eq!(norm(&a), 5.0);
        assert!(cosine_similarity(&a, &b).abs() < 1e-15);
        assert!((cosine_similarity(&a, &a) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn add_and_mse_are_elementwise() {
        assert_eq!(add(&[1.0, 2.0], &[10.0, 20.0]), vec![11.0, 22.0]);
        assert_eq!(mean_squared_error(&[1.0, 3.0], &[1.0, 1.0]), 2.0);
        assert_eq!(max_abs_diff(&[1.0, -2.0], &[1.5, 2.0]), 4.0);
    }
}
