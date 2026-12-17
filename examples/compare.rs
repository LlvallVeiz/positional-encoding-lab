//! Compact comparison example: `cargo run --example compare`.
//!
//! The full tour is the binary (`cargo run`); this example shows the
//! library API in a dozen lines and prints the decay table on its own.

use positional_encoding_lab::analysis::decay_table;
use positional_encoding_lab::learned::LearnedEmbedding;
use positional_encoding_lab::rope::Rope;
use positional_encoding_lab::sinusoidal::Sinusoidal;

fn main() {
    let sinusoidal = Sinusoidal::new(64);
    let learned = LearnedEmbedding::new(512, 64, 42);
    let rope = Rope::new(64);

    println!("parameters: sinusoidal 0, learned {}, RoPE 0", learned.parameter_count());
    println!("PE(3)[0..4] = {:?}", &sinusoidal.encoding(3)[..4]);
    println!("learned row 511 exists: {}", learned.lookup(511).is_some());
    println!("learned row 512 exists: {}", learned.lookup(512).is_some());
    println!("RoPE theta ladder: pair 0 = {:.6}, pair 31 = {:.6}", rope.theta(0), rope.theta(31));

    println!("\ndelta  sinusoidal  rope_mean_abs");
    for row in decay_table(64, &[0, 4, 16, 64, 256, 1024], 512, 42) {
        println!("{:5}  {:10.4}  {:13.4}", row.delta, row.sinusoidal, row.rope_mean_abs);
    }
}
