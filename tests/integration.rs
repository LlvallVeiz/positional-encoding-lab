//! End-to-end checks across the three schemes, using only the public API.

use positional_encoding_lab::analysis::{decay_table, extrapolation_table, relative_shift_errors};
use positional_encoding_lab::learned::LearnedEmbedding;
use positional_encoding_lab::rng::Rng;
use positional_encoding_lab::rope::Rope;
use positional_encoding_lab::sinusoidal::Sinusoidal;
use positional_encoding_lab::vector::{cosine_similarity, dot, norm};

#[test]
fn all_three_schemes_agree_position_zero_is_special() {
    // Sinusoidal PE(0) is (0,1,0,1,...); RoPE at 0 is the identity; a
    // learned row 0 is just whatever training made it — no structure.
    let pe0 = Sinusoidal::new(6).encoding(0);
    assert_eq!(pe0, vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);

    let rope = Rope::new(6);
    let x = vec![0.3, -1.2, 2.0, 0.0, 0.7, -0.4];
    assert_eq!(rope.apply(&x, 0), x);

    let learned = LearnedEmbedding::new(6, 6, 42);
    assert!(learned.lookup(0).is_some());
}

#[test]
fn nearby_positions_are_more_similar_than_distant_ones() {
    let enc = Sinusoidal::new(64);
    let near = cosine_similarity(&enc.encoding(100), &enc.encoding(101));
    let far = cosine_similarity(&enc.encoding(100), &enc.encoding(612));
    assert!(near > 0.9, "near cosine {near}");
    assert!(far.abs() < near, "far cosine {far}");
}

#[test]
fn rope_and_sinusoidal_share_the_frequency_ladder() {
    // Both use theta_i = base^(-2i/d); that shared ladder is why their
    // decay curves in the analysis track each other.
    let sinusoidal = Sinusoidal::new(64);
    let rope = Rope::new(64);
    for pair in 0..32 {
        assert!((sinusoidal.theta(pair) - rope.theta(pair)).abs() < 1e-15);
    }
}

#[test]
fn learned_table_can_represent_sinusoids_but_not_extend_them() {
    let targets = Sinusoidal::new(16).table(32);
    let mut learned = LearnedEmbedding::new(32, 16, 1);
    let history = learned.fit(&targets, 100, 0.3);
    assert!(*history.last().unwrap() < 1e-12);
    // The fit is perfect inside the table and meaningless outside it:
    // there is no row 32, however well rows 0..32 match the formula.
    assert!(learned.lookup(32).is_none());
    assert!(dot(&targets[31], &targets[31]) > 0.0);
}

#[test]
fn attention_style_scores_decay_with_distance_on_average() {
    let rope = Rope::new(64);
    let mut rng = Rng::new(99);
    let mean_abs = |delta: i64, rng: &mut Rng| {
        (0..256)
            .map(|_| {
                let q = rng.unit_vector(64);
                rope.score_relative(&q, &q, delta).abs()
            })
            .sum::<f64>()
            / 256.0
    };
    let near = mean_abs(1, &mut rng);
    let far = mean_abs(512, &mut rng);
    assert!(near > 0.85, "near {near}");
    assert!(far < 0.35, "far {far}");
}

#[test]
fn analysis_tables_are_internally_consistent() {
    let rows = decay_table(32, &[0, 10, 100], 128, 5);
    assert_eq!(rows.len(), 3);
    assert!((rows[0].rope_mean - 1.0).abs() < 1e-12);

    let extra = extrapolation_table(32, 128, &[127, 128], 64, 5);
    assert!(extra[0].learned_defined);
    assert!(!extra[1].learned_defined);
    assert!((extra[1].sinusoidal_norm - norm(&Sinusoidal::new(32).encoding(128))).abs() < 1e-12);

    let (a, b) = relative_shift_errors(32, 5);
    assert!(a < 1e-12 && b < 1e-12);
}
