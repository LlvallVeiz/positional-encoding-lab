//! Command-line tour of the three positional encodings.
//!
//! Prints, in order: a sinusoidal table, the wavelength ladder, a learned
//! table fitting sinusoidal targets by gradient descent, RoPE's
//! relative-offset identity on concrete positions, dot-product decay versus
//! distance, and length-extrapolation behaviour. Every number is computed
//! live from the library with fixed seeds, so the output reproduces exactly
//! (see `examples/output.txt`).

use positional_encoding_lab::analysis::{decay_table, extrapolation_table, relative_shift_errors};
use positional_encoding_lab::learned::LearnedEmbedding;
use positional_encoding_lab::rng::Rng;
use positional_encoding_lab::rope::Rope;
use positional_encoding_lab::sinusoidal::Sinusoidal;
use positional_encoding_lab::vector::norm;

fn main() {
    println!("Positional Encoding Lab — sinusoidal vs learned vs RoPE (std-only Rust)");
    println!("========================================================================");

    sinusoidal_table();
    learned_fit();
    rope_identity();
    decay();
    extrapolation();
    verdict();
}

fn sinusoidal_table() {
    let enc = Sinusoidal::new(8);
    println!("\n1) Sinusoidal encoding PE(pos), d_model = 8 (Vaswani et al., 2017)");
    println!("   pos |    dim0    dim1    dim2    dim3    dim4    dim5    dim6    dim7");
    for pos in 0..8 {
        let row: Vec<String> = enc
            .encoding(pos)
            .iter()
            .map(|v| format!("{v:7.3}"))
            .collect();
        println!("   {pos:3} | {}", row.join(" "));
    }
    let wide = Sinusoidal::new(512);
    println!(
        "   d_model=512 wavelength ladder: pair 0 = {:.2} positions, pair 127 = {:.1}, pair 255 = {:.0}",
        wide.wavelength(0),
        wide.wavelength(127),
        wide.wavelength(255)
    );
    println!(
        "   ||PE(pos)|| is constant: pos 0 -> {:.6}, pos 100000 -> {:.6} (= sqrt(d/2))",
        norm(&wide.encoding(0)),
        norm(&wide.encoding(100_000))
    );
}

fn learned_fit() {
    let (max_len, d_model) = (128, 32);
    let targets = Sinusoidal::new(d_model).table(max_len);
    let mut table = LearnedEmbedding::new(max_len, d_model, 42);
    let history = table.fit(&targets, 80, 0.2);
    println!("\n2) Learned embedding table ({max_len} x {d_model} = {} parameters) fit to sinusoidal targets", table.parameter_count());
    println!("   gradient descent, lr = 0.2, mean squared error per epoch:");
    for epoch in [0, 1, 2, 5, 10, 20, 40, 80] {
        println!("   epoch {epoch:3}: MSE {:.6e}", history[epoch]);
    }
    println!(
        "   lookup(127) defined: {}; lookup(128) defined: {} <- the table ends, position 128 has no embedding",
        table.lookup(127).is_some(),
        table.lookup(128).is_some()
    );
}

fn rope_identity() {
    let rope = Rope::new(64);
    let mut rng = Rng::new(11);
    let q = rng.unit_vector(64);
    let k = rng.unit_vector(64);
    println!("\n3) RoPE (Su et al., 2021): score depends only on the relative offset");
    println!("   random unit q, k in d = 64; offset n - m = -5 throughout:");
    for (m, n) in [(5, 0), (10, 5), (100, 95), (5000, 4995)] {
        println!(
            "   score(q at m={m:4}, k at n={n:4}) = {:.12}",
            rope.score(&q, &k, m, n)
        );
    }
    println!(
        "   score from the offset alone, q . R_(-5) k = {:.12}",
        rope.score_relative(&q, &k, -5)
    );
    let (sin_err, rope_err) = relative_shift_errors(64, 42);
    println!("   max identity error over the sweep: sinusoidal shift {sin_err:.3e}, RoPE relative {rope_err:.3e}");
    println!(
        "   norm preservation: ||R_4096 q|| = {:.12} (||q|| = 1)",
        norm(&rope.apply(&q, 4096))
    );
}

fn decay() {
    let deltas = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096];
    let rows = decay_table(64, &deltas, 512, 42);
    println!("\n4) Dot-product decay with distance (d_model = 64)");
    println!("   sinusoidal: exact PE(0).PE(delta)/||PE||^2");
    println!("   RoPE: mean over 512 random unit vectors q = k of (R_0 q).(R_delta q)");
    println!("   delta | sinusoidal | RoPE mean | RoPE mean |score| | RoPE max |score|");
    for row in &rows {
        println!(
            "   {:5} | {:10.4} | {:9.4} | {:16.4} | {:15.4}",
            row.delta, row.sinusoidal, row.rope_mean, row.rope_mean_abs, row.rope_max_abs
        );
    }
    println!("   reading: both decay from 1 and oscillate around a small value; the");
    println!("   decay is statistical, not monotone — distant positions do not vanish,");
    println!("   they dephase. The slow pairs are what keep large offsets distinguishable.");
}

fn extrapolation() {
    let positions = [511, 512, 1024, 4096, 16384, 65536];
    let rows = extrapolation_table(64, 512, &positions, 256, 42);
    println!("\n5) Length extrapolation: trained/designed length 512, d_model = 64");
    println!("   pos   | ||PE(pos)|| | nearest-train cosine | learned row? | ||R_pos q|| | RoPE mean |self-score|");
    for row in &rows {
        println!(
            "   {:5} | {:11.4} | {:20.4} | {:12} | {:11.4} | {:22.4}",
            row.pos,
            row.sinusoidal_norm,
            row.sinusoidal_nearest_train_cosine,
            if row.learned_defined { "yes" } else { "NO" },
            row.rope_norm,
            row.rope_mean_abs_self_score
        );
    }
    println!("   reading: sinusoidal and RoPE are *defined* at any position (constant");
    println!("   norms); the learned table simply has no row past 511. Defined is not");
    println!("   the same as generalises — a model still meets angles/rows it never");
    println!("   trained on, which is why RoPE base scaling exists (see RESEARCH.md).");
}

fn verdict() {
    println!("\nSummary");
    println!("   sinusoidal: zero parameters, defined everywhere, relative shift is a");
    println!("               rotation, but position enters as an absolute additive signal.");
    println!("   learned:    flexible inside the trained length (fits sinusoids to");
    println!("               MSE < 1e-9 above), undefined one step past it.");
    println!("   RoPE:       zero parameters, relative offset is exact in the score,");
    println!("               norm-preserving, decays statistically with distance.");
}
