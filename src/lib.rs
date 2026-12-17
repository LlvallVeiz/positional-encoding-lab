//! # Positional Encoding Lab
//!
//! Three ways to tell a Transformer where a token sits, implemented from
//! first principles in std-only Rust — no external crates, no ML framework:
//!
//! * [`sinusoidal`] — fixed sine/cosine encodings added to the token
//!   embedding (Vaswani et al., 2017).
//! * [`learned`] — a trainable embedding table, one row per position
//!   (BERT, GPT-2), including a gradient-descent fit that proves the table
//!   can learn the sinusoidal solution inside its length.
//! * [`rope`] — rotary embeddings (RoPE, Su et al., 2021) that rotate
//!   queries and keys so the attention score depends only on the relative
//!   offset between positions.
//!
//! [`analysis`] measures the properties the papers claim: relative-shift
//! invariance, dot-product decay with distance, and behaviour past the
//! trained length. Run `cargo run` for the full table, `cargo test` for the
//! identity checks. Sources and discussion live in `docs/RESEARCH.md`.

pub mod analysis;
pub mod learned;
pub mod rng;
pub mod rope;
pub mod sinusoidal;
pub mod vector;
