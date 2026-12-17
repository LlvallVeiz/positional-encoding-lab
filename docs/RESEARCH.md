# Research notes — positional encodings

Why this lab compares these three schemes, what the papers actually claim,
and where the measurements in this repo agree with or qualify those claims.

## The problem

Self-attention is permutation-equivariant: shuffle the input tokens and the
outputs shuffle identically, because nothing in `softmax(QKᵀ/√d)V` knows
which token came first. Position information has to be injected somewhere.
The three schemes here are the three historically important answers:

1. **Add a fixed function of absolute position** to the token embedding
   (sinusoidal, Vaswani et al., 2017).
2. **Add a learned vector per absolute position** (BERT, GPT-2).
3. **Rotate queries and keys** so the attention score itself becomes a
   function of relative offset (RoPE, Su et al., 2021).

A fourth family — relative-position biases added to the attention logits
(Shaw et al., 2018; T5's bucketed bias; ALiBi, Press et al., 2022) — is
discussed at the end but not implemented, to keep the comparison focused.

## Sinusoidal encoding (Vaswani et al., 2017)

Section 3.5 of *Attention Is All You Need* defines
`PE(pos, 2i) = sin(pos / 10000^(2i/d))` and
`PE(pos, 2i+1) = cos(pos / 10000^(2i/d))`, added to the (scaled) token
embeddings. Two design arguments are given in the paper:

- The wavelengths form a geometric progression from `2π` to `10000·2π`
  positions, so every pair of positions has a distinctive pattern across
  pairs. In this repo's `d_model = 512` check, pair 0 has wavelength 6.28
  positions and pair 255 has wavelength 60,611 positions (the last pair
  stops short of the full `10000·2π ≈ 62,832` because the exponent is
  `2·255/512`, not 1).
- For any fixed offset `k`, `PE(pos + k)` is a linear function of
  `PE(pos)` — concretely, a per-pair rotation by `k·theta_i` — which the
  authors hypothesise makes relative positions easy for the model to
  attend to. The lab verifies this identity numerically: maximum error
  `2.021e-13` over the sweep in `src/analysis.rs` (pure floating-point
  rounding at large angles).

The paper also reports trying learned positional embeddings instead and
finding the two "nearly identical" in quality, choosing sinusoids because
they might allow extrapolation to longer sequences. That last hope is the
weak point of the scheme: the encoding is *defined* at any length (this
repo confirms `‖PE(pos)‖ = √(d/2)` unchanged out to position 100,000), but
a trained model has only ever seen the encodings inside its training
length, and later work (Kazemnejad et al., 2023) shows length
generalisation depends heavily on the scheme and training setup, not just
on the encoding being defined. In this lab's extrapolation table, the
nearest training-range encoding to `PE(512)` (training length 512) still
has cosine similarity 0.9662 — position 512 looks almost like position
511 — while by position 4096 the nearest training encoding is down to
0.1971, i.e. genuinely unlike anything trained on.

A related exact fact the lab uses: `PE(m)·PE(n) = Σ_i cos((m−n)·theta_i)`
depends only on the offset. So even the *absolute* sinusoidal scheme has
a relative dot product — the difference from RoPE is where that structure
lives (in the input vectors, entangled with token content, versus in the
query/key geometry itself).

## Learned absolute embeddings (BERT, GPT-2)

BERT (Devlin et al., 2019) sums token, segment, and learned position
embeddings with a maximum of 512 positions; GPT-2 (Radford et al., 2019)
uses learned position embeddings up to its 1024-token context. The scheme
is maximally flexible inside its length: this lab's gradient-descent fit
shows a `128 × 32` table learning the sinusoidal table to MSE
`1.635020e-16` in 80 epochs, so nothing about the sinusoidal solution is
unrepresentable. The cost is the hard wall: there is no row for position
`max_len`, so longer inputs must be truncated, windowed, or handled by
interpolating/extending the table after the fact. The parameter cost is
also real at scale — `512 × 768 = 393,216` parameters for BERT-base,
versus zero for the other two schemes here.

## RoPE (Su et al., 2021)

RoFormer derives the rotation from a requirement: the attention score
between positions `m` and `n` should be some function `g(q, k, m − n)`.
In two dimensions the solution is to rotate `q` by `m·theta` and `k` by
`n·theta`; RoPE stacks such 2-D rotations across dimension pairs with the
same geometric frequency ladder as the sinusoidal encoding
(`theta_i = 10000^(−2i/d)`), applied to queries and keys only. The lab
verifies the resulting identity `(R_m q)·(R_n k) = qᵀ R_(n−m) k` to
`4.580e-15` over its sweep, and norm preservation (`‖R_4096 q‖ = 1` for a
unit `q`) exactly. RoPE was adopted by GPT-NeoX, PaLM, and the LLaMA
family (Touvron et al., 2023), among others.

Su et al. additionally argue for **long-term decay**: an upper bound on
the score that shrinks as the relative distance grows, because
high-frequency pairs dephase. This lab's measurement (mean absolute
self-score over 512 random unit vectors, `d = 64`) supports a qualified
version of that claim:

- Decay is real but slow and non-monotone: mean |score| falls from 1.0000
  at distance 0 to 0.1996 at distance 512, yet *rises* again to 0.2601 at
  distance 1024, and individual vectors still reach |score| 0.4374 at
  distance 4096. The slow pairs (wavelength up to ~47,000 positions at
  `d = 64`) barely rotate over these distances, so they keep distant
  positions partially aligned. "Decay" here means dephasing toward a
  small oscillating value, not vanishing.
- The sinusoidal dot product and the RoPE mean score track each other
  closely at every distance measured (e.g. 0.1854 vs 0.1885 at distance
  512), which is expected: both are governed by the same
  `Σ_i cos(delta·theta_i)` ladder. The schemes differ in mechanism, not
  in their frequency content.

## Length extrapolation and RoPE scaling

Being defined at any position is not the same as generalising, for RoPE
either: at positions far beyond training, the rotation angles — especially
of the slow pairs — enter ranges the model never saw. The practical fixes
all manipulate the frequency ladder: position interpolation (Chen et al.,
2023) scales positions down into the trained range; NTK-aware scaling
raises the base instead; YaRN (Peng et al., 2023) combines frequency-wise
interpolation with attention temperature scaling. LLaMA 3's base of
500,000 (versus the original 10,000) is the same idea baked in at training
time: slower slow-pairs, so long contexts stay distinguishable. This lab
exposes `with_base` on both encodings so that knob can be experimented
with, but it does not implement the scaling methods — they only mean
something inside a trained model, which this lab deliberately is not.

## What this lab does not show

- No trained Transformer: claims here are about the encodings' geometry
  (identities, decay, definedness), not about downstream task quality.
  Whether relative structure in the score beats absolute structure in the
  input is an empirical question the papers above answer at scale.
- No relative-bias schemes (Shaw et al., 2018; ALiBi, Press et al., 2022).
  ALiBi in particular — a fixed linear penalty on attention logits by
  distance, no position vectors at all — is the main alternative design
  point and extrapolates well in its paper's experiments.
- Learned-embedding training here fits a fixed target table; real training
  shapes the rows jointly with the rest of the network, which is exactly
  why they cannot be expected to follow a formula outside the trained
  length.

## References

- Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS 2017.
  https://arxiv.org/abs/1706.03762
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021).
  *RoFormer: Enhanced Transformer with Rotary Position Embedding.*
  https://arxiv.org/abs/2104.09864
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019).
  *BERT: Pre-training of Deep Bidirectional Transformers for Language
  Understanding.* https://arxiv.org/abs/1810.04805
- Radford, A., et al. (2019). *Language Models are Unsupervised Multitask
  Learners.* (GPT-2)
  https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Shaw, P., Uszkoreit, J., & Vaswani, A. (2018). *Self-Attention with
  Relative Position Representations.* https://arxiv.org/abs/1803.02155
- Press, O., Smith, N. A., & Lewis, M. (2022). *Train Short, Test Long:
  Attention with Linear Biases Enables Input Length Extrapolation.*
  https://arxiv.org/abs/2108.12409
- Touvron, H., et al. (2023). *LLaMA: Open and Efficient Foundation
  Language Models.* https://arxiv.org/abs/2302.13971
- Chen, S., Wong, S., Chen, L., & Tian, Y. (2023). *Extending Context
  Window of Large Language Models via Positional Interpolation.*
  https://arxiv.org/abs/2306.15595
- Peng, B., Quesnelle, J., Fan, H., & Shippole, E. (2023). *YaRN:
  Efficient Context Window Extension of Large Language Models.*
  https://arxiv.org/abs/2309.00071
- Kazemnejad, A., et al. (2023). *The Impact of Positional Encoding on
  Length Generalization in Transformers.* https://arxiv.org/abs/2305.19466
