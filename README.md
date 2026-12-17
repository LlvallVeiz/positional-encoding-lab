# Positional Encoding Lab — Sinusoidal vs Learned vs RoPE in Rust

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

Three ways to tell a Transformer where a token sits, implemented from first
principles in **std-only Rust** — no external crates, no ML framework:
sinusoidal absolute encodings (Vaswani et al., 2017), learned absolute
embeddings (BERT, GPT-2), and rotary position embeddings, RoPE (Su et al.,
2021). Beyond implementing them, the lab *measures* the properties the
papers claim: relative-shift invariance holds to **4.580e-15** for RoPE,
a learned table fits the sinusoidal table to MSE **1.635020e-16** inside
its length and has no row at all one step past it, and the dot product
between positions decays from 1.0000 to a mean |score| of **0.1996** at
distance 512 — then rises again to 0.2601 at distance 1024, because the
decay is dephasing, not vanishing. Every number below comes from a real
seeded run of this code (`examples/output.txt`) and reproduces exactly.

## Why position needs injecting at all

Self-attention is permutation-equivariant: shuffle the tokens and the
outputs shuffle identically. Position has to be added somewhere, and the
three schemes differ in *where*:

| Scheme | Mechanism | Parameters | Relative structure | Past trained length |
|--------|-----------|-----------:|--------------------|---------------------|
| Sinusoidal | add fixed `PE(pos)` to token embedding | 0 | shift = per-pair rotation; dot product depends only on offset | defined, but angles unseen in training |
| Learned | add trainable `table[pos]` | `max_len · d` | whatever training discovers | **undefined** — no row exists |
| RoPE | rotate queries/keys by `pos · theta_i` | 0 | exact: score depends only on `n − m` | defined; base scaling used in practice |

## The three encodings

**Sinusoidal.** `PE(pos, 2i) = sin(pos / 10000^(2i/d))`,
`PE(pos, 2i+1) = cos(pos / 10000^(2i/d))`. Each dimension pair rotates at
its own frequency; at `d_model = 512` the wavelength ladder runs from
6.28 positions (pair 0) to 60,611 positions (pair 255). Nearby positions
differ in the fast pairs, distant ones in the slow pairs. `‖PE(pos)‖` is
constant — 16.000000 at both position 0 and position 100,000 for
`d = 512` — because each pair contributes `sin² + cos² = 1`.

**Learned.** A `max_len × d_model` table trained by gradient descent.
Fitting a `128 × 32` table (4,096 parameters) to sinusoidal targets with
the lab's own optimiser loop:

```
epoch   0: MSE 5.237514e-1
epoch   5: MSE 5.623738e-2
epoch  10: MSE 6.038443e-3
epoch  20: MSE 6.961851e-5
epoch  40: MSE 9.253887e-9
epoch  80: MSE 1.635020e-16
lookup(127) defined: true; lookup(128) defined: false
```

Inside its length the learned table can represent the sinusoidal solution
essentially exactly. Outside it, there is nothing to look up — that hard
wall, not representational power, is the scheme's weakness. (At BERT-base
scale the table costs `512 × 768 = 393,216` parameters; the other two
schemes cost zero.)

**RoPE.** No vector is added. Each query/key pair `i` at position `m` is
rotated by `m · theta_i` with the same frequency ladder
`theta_i = 10000^(−2i/d)`, so
`(R_m q) · (R_n k) = qᵀ R_(n−m) k`: the attention score sees only the
relative offset. Measured on random unit `q, k` in `d = 64`, offset −5:

```
score(q at m=   5, k at n=   0) = 0.175059012902
score(q at m=  10, k at n=   5) = 0.175059012902
score(q at m= 100, k at n=  95) = 0.175059012902
score(q at m=5000, k at n=4995) = 0.175059012902
score from the offset alone, q . R_(-5) k = 0.175059012902
```

Maximum identity error over the analysis sweep: sinusoidal shift
`2.021e-13`, RoPE relative `4.580e-15` — floating-point rounding, as it
should be. Rotations also preserve norms exactly: `‖R_4096 q‖ = 1` for a
unit `q`.

## Measured: dot-product decay with distance

`d_model = 64`; sinusoidal is the exact normalised dot product, RoPE is
averaged over 512 random unit vectors with `q = k` (the most favourable
case for a large score):

| delta | sinusoidal | RoPE mean | RoPE mean \|score\| | RoPE max \|score\| |
|------:|-----------:|----------:|--------------------:|-------------------:|
| 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 1 | 0.9662 | 0.9660 | 0.9660 | 0.9940 |
| 4 | 0.7479 | 0.7478 | 0.7478 | 0.9416 |
| 16 | 0.6054 | 0.6100 | 0.6100 | 0.8677 |
| 64 | 0.4346 | 0.4375 | 0.4375 | 0.7100 |
| 256 | 0.3537 | 0.3564 | 0.3568 | 0.6534 |
| 512 | 0.1854 | 0.1885 | 0.1996 | 0.5640 |
| 1024 | 0.2629 | 0.2586 | 0.2601 | 0.5396 |
| 4096 | 0.0035 | 0.0093 | 0.1014 | 0.4374 |

Two honest observations. First, the sinusoidal and RoPE curves track each
other closely at every distance, because both are governed by the same
`Σ_i cos(delta · theta_i)` frequency ladder — the schemes differ in
mechanism, not frequency content. Second, Su et al.'s long-term decay is
real but statistical and non-monotone: the score *rises* from distance
512 to 1024, and some vectors still score 0.4374 at distance 4096. The
slow pairs barely rotate over these distances, so distant positions
dephase toward a small oscillating value rather than vanishing.

## Measured: length extrapolation

Trained/designed length 512, `d_model = 64`:

| pos | ‖PE(pos)‖ | nearest-train cosine | learned row? | ‖R_pos q‖ | RoPE mean \|self-score\| |
|----:|----------:|---------------------:|:------------:|----------:|-------------------------:|
| 511 | 5.6569 | 1.0000 | yes | 1.0000 | 0.2114 |
| 512 | 5.6569 | 0.9662 | **NO** | 1.0000 | 0.2003 |
| 1024 | 5.6569 | 0.4140 | **NO** | 1.0000 | 0.2754 |
| 4096 | 5.6569 | 0.1971 | **NO** | 1.0000 | 0.0978 |
| 16384 | 5.6569 | 0.1720 | **NO** | 1.0000 | 0.2929 |
| 65536 | 5.6569 | 0.2235 | **NO** | 1.0000 | 0.1334 |

Sinusoidal and RoPE are *defined* at any position with constant norms;
the learned table simply ends. But defined is not the same as
generalises: position 512's encoding is still 0.9662-similar to a trained
one, while by 4096 the nearest trained encoding is down to 0.1971 — a
model meets geometry it never trained on, which is why RoPE base scaling
(position interpolation, NTK-aware scaling, YaRN; LLaMA 3's base of
500,000) exists. See `docs/RESEARCH.md` for the full discussion and
sources.

## Run it

```bash
cargo run                    # full tour: tables, identities, decay, extrapolation
cargo run --example compare  # compact API demo + decay table
cargo test                   # 29 tests: unit + integration identity checks
cargo clippy --all-targets -- -D warnings
```

No dependencies; any stable Rust toolchain works. Output is deterministic
(fixed seeds, own xorshift64* RNG) and matches `examples/output.txt`.

## Project layout

```
src/
  sinusoidal.rs  Vaswani et al. encoding, closed-form dot, shift rotation
  learned.rs     trainable table, gradient-descent fit, hard length wall
  rope.rs        rotary embeddings, relative-score identity
  analysis.rs    decay table, identity-error sweep, extrapolation table
  vector.rs      dot / norm / cosine helpers
  rng.rs         deterministic xorshift64* + Box–Muller
  lib.rs         crate docs and module map
  main.rs        CLI tour printing every table above
tests/
  integration.rs cross-scheme checks through the public API only
examples/
  compare.rs     compact example binary
  output.txt     captured real output of `cargo run`
docs/
  RESEARCH.md    paper-by-paper notes, claims vs measurements, references
```

## Limitations

- Geometry, not downstream quality: there is no trained Transformer here,
  so nothing is claimed about task accuracy — only about the encodings'
  identities, decay, and definedness, which are exact or measured.
- Relative-bias schemes (Shaw et al. 2018; ALiBi, Press et al. 2022) are
  discussed in `docs/RESEARCH.md` but not implemented.
- The learned-table fit targets a fixed sinusoidal table; real training
  shapes rows jointly with the network. The point shown — representable
  inside the length, undefined outside — does not depend on that.
- Decay numbers are for `d_model = 64`, base 10,000, random unit vectors
  with `q = k`. Wider heads have slower slow-pairs and decay more slowly
  still; `with_base` is exposed for experimenting.

## References

Vaswani et al. (2017), *Attention Is All You Need*;
Su et al. (2021), *RoFormer*;
Devlin et al. (2019), *BERT*;
Radford et al. (2019), GPT-2;
Shaw et al. (2018); Press et al. (2022), ALiBi;
Touvron et al. (2023), LLaMA;
Chen et al. (2023), position interpolation;
Peng et al. (2023), YaRN;
Kazemnejad et al. (2023), length generalisation.
Full citations with URLs in [`docs/RESEARCH.md`](docs/RESEARCH.md).

## License

MIT — see [LICENSE](LICENSE).
