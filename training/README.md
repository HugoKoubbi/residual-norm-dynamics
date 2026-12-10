# How the three phases of the norm profile form during training

`stat/` found that, in trained models, log ‖x_t‖ follows three straight segments along depth: a fast start, a slow middle, a fast end. `growth/` found that untrained networks show none of this: their norm is a random walk, ‖x_t‖² ≈ α + βt. This page follows **one training run at a time**, through its intermediate checkpoints, to see when and how the first picture replaces the second.

Measured: **Pythia 160M and 410M** (25 checkpoints each, from step 0 to the end of training, 300B tokens) and **SmolLM2 135M** (8 checkpoints, 250B to 2T tokens). Pythia 1.4B and 2.8B can be run on Colab (`notebooks/training_colab.ipynb`). Every number below comes from `training_summary.csv` or from the scripts in `exploration/`.

## Which checkpoints, and are they comparable with the other models?

| suite | block | checkpoints | step 0 |
|---|---|---|---|
| SmolLM2 135M | sequential pre-norm (Llama type), **the architecture of the 20 models studied** | every ~250B tokens | no |
| Pythia 160M (L = 12), 410M (L = 24) | GPT-NeoX, **parallel** residual: x_(t+1) = x_t + Attn(LN₁ x_t) + MLP(LN₂ x_t) | steps 0, 1, 2, 4, …, 512, then 1000 to 143000 spaced roughly geometrically; 2.1M tokens per step | yes, the initialisation used for training |

- **Pythia is comparable for this question.** In a parallel block both norms read the same block input x_t, so the profile ‖x_t‖, t = 0..L, is defined exactly as in `stat/`. The only thing missing is the point x_t + a_t between attention and MLP, which `stat/` does not use. Both Pythia sizes saw the same data in the same order.
- **SmolLM checkpoints come too late to see the formation.** The first one is already in the trained shape (section 2).
- **Same measurement as `stat/`.** The corpus, tokenisation, token selection (position 0 excluded) and float32 are those of `stat/`. Recomputed with `prenorm-training`, the final SmolLM2-135M gives the saved run's median norms to within 6·10⁻⁸. On every checkpoint, the attention and MLP outputs add up to x_(t+1) − x_t to within 2·10⁻⁶ (Pythia) and 6·10⁻⁵ (SmolLM2). The recorded mean vectors match a separate computation to within 3·10⁻⁸.
- **The last SmolLM2 intermediate checkpoint is not the released model.** `step-1920000` (2T tokens) differs from the released SmolLM2-135M of `stat/` by up to 37% in median norm.

## In short: five stages, the same in both Pythia sizes

| stage | steps (tokens) | γ in dR/dt = c R^γ | what changes |
|---|---|---|---|
| I | 0 – 4 | −0.90 (160M), −0.85 (410M) | nothing: a random walk |
| II | 8 – 128 (17M – 268M) | rises to +1.00 (160M), +0.80 (410M) at step 128 | the MLPs write a common component coherently along depth (section 5) |
| III | 256 – 3000 (0.5B – 6.3B) | falls back to −0.80 (160M, step 2000), −0.85 (410M, step 1000) | the MLP alignment fades; the first block's gain grows ×2.5–3.4 |
| IV | 4000 – 66000 (8.4B – 138B) | rises steadily to +2.80 in both | the three phases with a fast end; attention aligns along the common direction |
| V | 99000 – 143000 (208B – 300B) | falls to +1.45 (160M), +2.55 (410M) | the block-to-block coherence drops; in the last third the MLPs write against x̂ |

- **The two sizes are almost synchronised in tokens.** γ and the shape cross the same values at the same steps (figure `shape.png`).
- **Stage IV holds the shape of `stat/` for over 100B tokens.** The middle is the slowest phase, the end is fast, and the end phase starts at a fixed fraction of the depth (Pythia-160M: block 8 of 12 = 0.67; 410M: block 15 of 24 = 0.625; `stat/`: ~0.66).
- **Section 6 shows the five stages in three more figures:** all statistics on one token axis, maps along depth × training, and the profile shapes stage by stage.
- **Stage II reaches a slow middle only briefly, around its peak.** At step 128 the rates are 24, 17, 24% per block for 160M and 16, 9, 13% for 410M. Its breakpoints still move: for 410M the end phase starts at block 8, 19, then 9 at steps 64, 128 and 256.

## 1. The shape at every checkpoint

![profiles](figures/profiles.png)

**How to read it.**

- **Top:** the median token norm at every block input, on a log scale. At most 8 checkpoints per suite, evenly spaced in log tokens, from light (early) to dark (late); all 25 are in the table. For SmolLM2, the dashed grey line is the untrained network of `untrained/`, initialised by Transformers rather than by the training code (no step 0 is published).
- **Bottom:** the same curves from block 2 to L−1, rescaled to go from 0 to 1. On the dotted diagonal the norm grows at a constant rate (one exponential). Above the diagonal the curve is concave: fast, then slower, as in a random walk. Below it the curve is convex: slower, then faster, as in the trained models of `stat/`.

**What we see.**

- **Pythia:** the earliest curves (light) are concave, the middle ones close to the diagonal, the latest (dark) convex.
- **The level grows with training.** For example, the median norm at the last block input of Pythia-410M goes from 11 (step 0) to 106 at step 66000.
- **The final Pythia-410M curve (darkest) is different:** flat from block 7 to block 15, steep from 15 to 21, flat again to block 24.
- **SmolLM2:** all checkpoints are convex and almost on top of each other. The last one has a lower level but the same shape.

## 2. From a random walk to three phases

![shape](figures/shape.png)

**How to read it.**

- **(a) Share of the growth done at mid-depth:** (log R_m − log R_2)/(log R_(L−1) − log R_2), where R_t is the median norm and m the middle of [2, L−1]. It is 0.5 for one exponential, above 0.5 for a random walk, below 0.5 for the trained shape. Bands: 95% bootstrap intervals over the 64 texts (mostly narrower than the markers).
- **(b) The exponent γ of dR/dt = c R^γ** fitted on blocks 2 to L−1, as in `growth/`: γ = −1 for a random walk, 0 for constant increments, 1 for exponential growth, above 1 faster than exponential.
- **(c) AICc of the random walk minus AICc of the three-phase fit:** above 0 the three phases describe the curve better despite their 4 extra parameters.
- **'init'** is not on the token axis and is never joined to the curves. Filled: step 0 of the training run. Hollow: the untrained network built by Transformers.

**What we see.**

- **(b) shows the five stages most clearly,** and the two Pythia curves nearly coincide. Both:
  - stay at −0.9 until step 4;
  - peak at step 128 (268M tokens);
  - fall back near −0.8 around steps 1000–2000 (2–4B tokens);
  - climb to 2.8 by step 66000 (138B tokens);
  - drop at the end.
- **(a) follows the same pattern.** The share falls from 0.70 (160M) and 0.74 (410M) at step 0 to 0.50 and 0.53 at step 128. It goes back up to 0.64 (160M, step 1000) and 0.69 (410M, step 512), then falls to 0.24 (160M, step 66000) and 0.29 (410M, steps 99000–143000).
- **(c) is not a test of the shape on its own.** At Pythia-410M's step 0, ΔAICc is already +10.6, although γ = −0.85 and the three fitted rates fall (18%, 7%, 3% per block). With 24 layers, six parameters simply describe a concave curve better than two. Read (c) with (a) and (b).
- **SmolLM2:** from 250B to 2T tokens, γ = 1.4–1.7 and the share 0.39–0.44. It is in the trained shape throughout.

## 3. The three phases, checkpoint by checkpoint

![rates](figures/rates.png)

**How to read it.** The three-phase fit of `stat/` at every checkpoint. **Top:** growth per block in each phase, e^λ − 1. **Bottom:** where the phases change, as a fraction of the depth. Bands: 95% bootstrap intervals.

**What we see.**

- **Stages I–III: the start phase is the fastest.** At step 0 the rates fall from one phase to the next (λ1 > λ2 > λ3: 21, 11, 6% per block for 160M; 18, 7, 3% for 410M). These are three chords of one concave curve, not three regimes (`growth/`, section 1).
- **Stage II: the end phase catches up** (160M step 128: λ3 = 24% vs λ1 = 24%; 410M step 128: λ3 = 13% vs λ1 = 16%). It falls back in stage III.
- **Stage IV: the three phases of `stat/`.** λ3 grows steadily (160M: 11% at step 3000 → 27% at step 66000; 410M: 6% at step 3000 → 12% at step 99000), while λ2 stays the smallest in 410M (1.5–3.3% per block). The start of the end phase no longer moves:
  - Pythia-160M: block 8 of 12 (0.67) in 9 of the 10 checkpoints from step 3000 to 66000 (block 7 at step 6000);
  - Pythia-410M: block 15 of 24 (0.625) at every checkpoint from step 1000 to 99000.
- **Stage V: the fit changes.** At the end of training Pythia-160M's end phase slows down (λ3 = 11% at steps 99000–143000). The final Pythia-410M curve no longer fits the stage-IV pattern: 2%, 19% and 4% per block, with breakpoints at blocks 16 and 20.
- **SmolLM2 (stage IV throughout):** τ2/L stays at 0.67–0.70, λ2 at 4.7–5.5% per block, λ3 at 10.7–14.9%. Between 500B and 750B tokens, λ1 falls from 15% to 8.5% per block and τ1 moves from block 4 to block 9–10.

## 4. Where the growth comes from

![updates](figures/updates.png)

**How to read it.**

- **Top:** the median update size ‖x_(t+1) − x_t‖ per block along relative depth (at most 8 checkpoints).
- **Bottom:** an exact split of the growth of the squared norm in one block,

  ‖x_(t+1)‖² − ‖x_t‖² = 2‖x_t‖⟨x̂_t, a_t⟩ + 2‖x_t‖⟨x̂_t, m_t⟩ + ‖Δx_t‖²,

  with a_t and m_t the attention and MLP outputs added in block t. Each term is averaged over tokens and summed over the last third of the depth (2L/3 ≤ t < L−1), then shown as a share of the total. For a random walk only the last term is non-zero on average.

**What we see.**

- **Stage I is pure random walk:** ‖Δx‖² accounts for 1.12 (160M) and 1.02 (410M) of the late growth, and the updates have the same size at every depth.
- **Stage II: the late growth comes from the MLP update along x̂_t.** By step 128 its share is 0.56 (160M) and 0.65 (410M); in 410M it peaks at 0.77 at step 512.
- **Stage III: the MLP's share collapses** (410M: 0.77 at step 512 → 0.13 at step 4000), and the random-walk part comes back.
- **Stage IV: attention carries the part along x̂_t** (160M: 0.21–0.28; 410M: 0.28–0.37), the MLP less (−0.02 to +0.26), and the random-walk part is about half (0.44–0.75). The updates now grow along depth: from block 2 to block L−2, ×1.3–2.3 (160M) and ×1.9–2.3 (410M), against ×1.1 at step 0.
- **SmolLM2 (stage IV throughout):** the same split. Attention 0.20–0.41, MLP −0.06 to +0.17, random-walk part 0.44–0.86.
- **Stage V: in the last third the MLP writes against x̂_t.** In the final Pythia-160M, the MLP's mean radial term is negative in blocks 8, 9 and 10 (−206, −254, −316). The growth of ‖x‖² concentrates in the last block (13 630, against 21–148 in each of blocks 8–10). These are means over tokens, which a few very large tokens can dominate.

![weights](figures/weights.png)

**How to read it.** The Frobenius norm of each block's attention output projection (top) and MLP output projection (bottom), at most 8 checkpoints.

**What we see.**

- **The weights do not explain the growth of the updates along depth.** In SmolLM2, from block 2 to block 28, the attention output matrices grow ×1.26–1.69 and the MLP output matrices ×1.05–1.09, while the updates grow ×10.8–21.2. The norm gains of the blocks grow ×1.25–1.60. The rest must come from how the inputs of each block align with what its matrices amplify (section 5).
- **SmolLM2's level falls with its weights at the last checkpoint.** Between steps 1.68M and 1.92M, the median embedding row norm falls from 6.36 to 3.83, the mean ‖W_o‖ from 178 to 114 and the mean ‖W_down‖ from 315 to 204. The shape (section 2) does not change. This looks like the end of a learning-rate decay with weight decay; I have not checked SmolLM2's schedule.

## 5. A common component, written coherently along depth

![shared](figures/shared.png)

**How to read it.**

- x̄_ℓ, ā_ℓ and m̄_ℓ are the means over all tokens of the input of block ℓ and of its attention and MLP outputs. They are the part common to all tokens.
- **Top:** cos(m̄_ℓ, x̄_ℓ) along depth (at most 8 checkpoints): does block ℓ's common MLP output point along the residual's common direction?
- **Bottom:** at every checkpoint, three cosines averaged over the second half of the blocks:
  - cos(m̄_ℓ, x̄_ℓ) and cos(ā_ℓ, x̄_ℓ): MLP and attention against the residual's common direction;
  - cos(m̄_ℓ, m̄_(ℓ−1)): does each block's common MLP output point the same way as the previous block's?
- **Reading the values:** near 0, each block writes its common component in its own direction, and these steps add up orthogonally. Near 1, they add up coherently.

**What we see.**

- **Stage I:** all three cosines are 0.00 ± 0.02 in both sizes.
- **Stage II: the MLP aligns first.** cos(m̄_ℓ, x̄_ℓ) rises from 0.00–0.05 at step 8 to 0.54 at step 128 in both sizes, followed by the block-to-block coherence (0.46 and 0.45) and by attention (0.36 and 0.31).
- **Stage III: the MLP alignment fades** (160M: 0.10 at step 3000; 410M: 0.04). The coherence stays at 0.24–0.67, and attention starts to align (410M: 0.02 at step 512 → 0.28 at step 3000).
- **Stage IV: attention and the coherence are both high.** By the end of stage IV attention reaches 0.41–0.44, above the MLP (at most 0.37 for 160M and 0.29 for 410M). The block-to-block coherence peaks at 0.72 in both sizes.
- **Stage V: all three fall.** For 160M, the coherence drops to 0.15 at step 99000 and −0.03 at step 143000; for 410M, to 0.48 and 0.25.

### What the MLPs change in stage II: an experiment on Pythia-160M, steps 0 and 128

This is a numerical observation on one model; the scripts are in `exploration/`.

**The weights barely move.** From step 0 to step 128, the relative change ‖W_128 − W_0‖/‖W_0‖ is 4.2% for attention, 4.0% for the MLPs, 0.1% for the LayerNorm gains and 5.5% for the embedding. The Frobenius norms of the output matrices change by less than 0.7%.

**The MLP output matrices make the difference.** Each network below is step 0 or step 128 with one group of weights taken from the other checkpoint (`exploration/swap_components.py`, `swap_mlp_parts.py`):

| network | γ | share at mid-depth | ΔAICc (rw − 3 phases) |
|---|---|---|---|
| step 0 | −0.90 | 0.70 | −19 |
| step 128 | +1.00 | 0.50 | +41 |
| step 0 + MLP of step 128 | +1.05 | 0.49 | +46 |
| step 128 + MLP of step 0 | −0.05 | 0.60 | +2 |
| step 0 + attention of step 128 | −0.05 | 0.60 | +2 |
| step 0 + LayerNorms, or embedding, of step 128 | −0.90 | 0.70 | −19 |
| step 0 + MLP biases of step 128 | −0.90 | 0.70 | −19 |
| step 0 + MLP input matrices (h → 4h) of step 128 | −0.65 | 0.67 | −12 |
| step 0 + MLP output matrices (4h → h) of step 128 | +1.00 | 0.50 | +36 |

- **The MLP changes are sufficient and necessary for stage II;** most of the effect is in the output matrices.
- **Attention changes alone** give roughly constant increments (γ ≈ 0).
- **A consistency check:** "step 0 + attention of step 128" and "step 128 + MLP of step 0" differ only by the LayerNorms and the embedding, which have no effect, and they give the same numbers.

**What the output matrices do** (`exploration/shared_component.py`):

| block ℓ | 0 | 3 | 6 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|
| step 0: ‖m̄_ℓ‖ / median ‖m_ℓ‖ | 0.35 | 0.56 | 0.63 | 0.64 | 0.67 | 0.67 | 0.65 |
| step 0: cos(m̄_ℓ, x̄_ℓ) | 0.03 | −0.07 | −0.05 | −0.01 | −0.07 | −0.01 | −0.04 |
| step 128: ‖m̄_ℓ‖ / median ‖m_ℓ‖ | 0.27 | 0.43 | 0.48 | 0.62 | 0.74 | 0.83 | 0.91 |
| step 128: cos(m̄_ℓ, x̄_ℓ) | 0.03 | 0.07 | 0.21 | 0.49 | 0.64 | 0.73 | 0.82 |
| step 128: cos(m̄_ℓ, m̄_(ℓ−1)) | – | 0.06 | 0.14 | 0.41 | 0.54 | 0.66 | 0.78 |
| step 128: ‖m̄_ℓ‖ | 0.93 | 1.60 | 2.03 | 2.84 | 3.84 | 4.92 | 6.88 |

- **At initialisation each MLP already adds a large component common to all tokens** (35–67% of a typical MLP output), each block in its own direction. That is the random walk.
- **After 128 steps, in the second half of the network, these components point along the residual's common direction and along each other,** and they grow along depth (‖m̄_ℓ‖ 2.0 → 6.9). Updates that add up in one direction and grow with depth give the exponential profile.
- **Putting only the step-128 MLP output matrices into the step-0 network** reproduces the alignment (cos(m̄_11, x̄_11) = 0.75).

**What the common direction may encode** (`exploration/frequency_direction.py`). The mean residual at the input of the final norm, passed through the final norm and the unembedding, ranks the 684 tokens seen at least 3 times in the 64 texts by their frequency in those texts. Spearman +0.42 at step 128, against −0.01 at step 0. This fits the hypothesis that the common direction carries token frequencies. The frequencies come from ~10k WikiText tokens, not from Pythia's training data, so this is a weak test.

## 6. The five stages in three more figures

The stage boundaries are read off γ (table above). Each band edge is placed halfway, in log tokens, between the last checkpoint of one stage and the first checkpoint of the next. All numbers in this section come from the run files (`step*.npz`) or from `training_summary.csv`.

### 6a. Every statistic on one token axis

![stages](figures/stages.png)

**How to read it.**

- Five panels share the x axis (training tokens, log scale). Step 0 sits at "init", left of the separator, as a separate point.
- Grey and white bands are stages I–V.
- **(a)** γ, the growth law (−1: random walk, 0: constant increments, 1: exponential).
- **(b)** The mid-depth share: above 0.5 the profile is concave, below 0.5 it is convex (slow, then fast).
- **(c, d)** The exact split of ‖x_(t+1)‖² − ‖x_t‖², summed over the last third of the blocks (2L/3 ≤ t < L−1): the share written along x̂_t by the MLP (c) and by attention (d). The rest is ‖Δx_t‖².
- **(e)** cos(m̄_ℓ, m̄_(ℓ−1)), averaged over the second half of the blocks (section 5).

**What we see.**

- **In stage II, γ, the share and the MLP's radial share move together.** From step 8 to step 128:
  - γ goes from −0.75 to +1.00 (160M) and from −0.55 to +0.80 (410M);
  - the share goes from 0.69 to 0.50 (160M) and from 0.73 to 0.54 (410M);
  - the MLP's radial share in the last third goes from −0.02 to 0.56 (160M) and from 0.13 to 0.65 (410M).
- **The MLP's radial share outlasts stage II.** It stays at 0.54–0.59 (160M) and 0.62–0.77 (410M) until step 1000, while γ has already fallen back to −0.75 and −0.85. It then drops to −0.03 (160M) and 0.13 (410M) at step 4000. So the return to a random walk in stage III is not, or not only, the late MLPs ceasing to push the norm outward (see 6b).
- **Attention takes over at the III → IV boundary.** Its radial share in the last third goes from −0.04 (160M) and 0.02 (410M) at step 512 to 0.28 and 0.34 at step 4000, and stays at 0.21–0.28 (160M) and 0.28–0.37 (410M) through stage IV. In the same interval γ crosses 0 and keeps rising.
- **In stage V the 160M MLPs shrink the norm in the last third.** Their radial share is −0.63 at step 99000 and −2.81 at step 143000; the curve leaves the axis. For 410M it falls to −0.03.

### 6b. Along depth and through training

![maps](figures/maps.png)

**How to read it.**

- One panel per Pythia size and statistic. In each panel, a column is a checkpoint (evenly spaced, so the dense early steps get as much width as the late ones) and a row is a block. Black lines are stage boundaries.
- **Top row:** the growth of the median norm in block t, R_(t+1)/R_t − 1, divided by its mean over blocks 2..L−1 of the same checkpoint.
  - Red means the block grows faster than average, blue slower, white average.
  - This removes the overall scale, so the row shows only where along depth the growth happens.
  - Block 0, the embedding jump, is left out. The scale is clipped to [0, 3].
- **Middle row:** cos(m̄_ℓ, x̄_ℓ), block by block. Red means the common MLP output points along the common residual direction, blue against it.
- **Bottom row:** the same for attention, cos(ā_ℓ, x̄_ℓ).

**What we see.**

- **Stage I: the growth is at the bottom.**
  - Block 1 grows 4.1× (160M) and 6.6× (410M) faster than the average block; block 2 grows 2.3× and 3.6× faster.
  - The last third of the blocks grows at 0.48× and 0.44× the average.
  - The norm grows fastest at the start and slows down along depth. That is the concave random walk.
  - Both cosine rows are white: |cos| ≤ 0.07 in the last third.
- **Stage II: the top catches up, and the MLP turns red from the top down.**
  - At step 128, the last third grows at 1.16× (160M) and 1.03× (410M) the average. The growth is nearly uniform along depth: one exponential.
  - The MLP cosine in the last third is 0.67 in both sizes (block range 0.49–0.82 for 160M, 0.46–0.80 for 410M), against 0.16 and 0.14 at mid-depth.
- **Stage III: the growth returns to the bottom, and a slow middle appears.**
  - At step 1000, block 1 grows 3.8× (160M) and 5.4× (410M) faster than the average.
  - In 410M, blocks 5–14 turn blue. In block 11 the median norm even decreases, by 2–5% per checkpoint from step 1000 to step 6000.
  - Below the last third, the MLP cosine turns negative: mid-depth mean −0.17 (160M) and −0.27 (410M) at step 3000. These MLPs write against the common direction.
- **Stage IV: red at both ends, blue in the middle.**
  - Over the nine checkpoints of stage IV, the last third grows at 1.49–1.86× (160M) and 1.23–1.75× (410M) the average. The middle grows at 0.46–0.84× and 0.42–0.57×.
  - This is the fast–slow–fast profile of `stat/`, along depth.
  - Attention turns red over more and more blocks: cos(ā_ℓ, x̄_ℓ) > 0.3 in 6–10 of the 12 blocks (160M) and in 7 blocks at step 4000 rising to 16 of the 24 at step 66000 (410M).
  - The middle MLPs stay blue. At step 33000, cos(m̄_ℓ, x̄_ℓ) < −0.2 in 410M blocks 3, 5, 6, 7 and 10.
- **Stage V: the top changes.**
  - **160M, step 143000:** the norm is multiplied by 3.9 in the last block alone (+294%, 25× the average block).
  - **410M, step 143000:** blocks 16–20 still grow fast (12–21% per block), but blocks 21–23 nearly stop, and blocks 22 and 23 decrease slightly. The final fit of section 3 reflects this: 2, 19 and 4% per block, with breakpoints at blocks 16 and 20.
  - The MLP cosine at the top turns blue in both sizes: in the last third it reaches −0.37 (160M) and −0.55 (410M).

### 6c. The shape in each stage

![stage_shapes](figures/stage_shapes.png)

**How to read it.**

- One panel per stage, showing every checkpoint of that stage for both sizes.
- Each profile is rescaled to go from 0 at block 2 to 1 at block L−1: (log R_t − log R_2)/(log R_(L−1) − log R_2).
- The dotted diagonal is a constant rate, one exponential. A curve above it is concave, as in a random walk. A curve below it is convex: slow first, then fast.

**What we see.**

- **I:** concave and identical at every checkpoint. The share is 0.70 (160M) and 0.74 (410M).
- **II:** the curves fall toward the diagonal, down to a share of 0.50 (160M) and 0.54 (410M) at step 128.
- **III:** concave again. The share goes back up to 0.64 (160M, step 1000) and 0.69 (410M, step 512).
- **IV:** the curves cross the diagonal and become convex: a slow stretch, then a steep rise from relative depth ~0.65. The share falls steadily to 0.24 (160M, step 66000) and 0.31 (410M).
- **V:** for 410M the curve stays convex but changes form: nearly flat from relative depth about 0.3 to about 0.65, then steep, with share 0.29. For 160M it moves back toward the diagonal, with share 0.43 at step 143000.

**What the three figures add, taken together** (observations on two models):

- The concave profile of stage I and the concave profile of stage III are not the same state. In stage III the middle MLPs write against the common direction (6b), the first block's gain is ×2.5–3.4 larger (section 3), and in 410M a slow middle band is already in place.
- The fast end of stage IV is written by a different mechanism from the near-exponential of stage II. In stage IV attention carries the late radial growth; in stage II the MLPs did.

## Summary

**Measured (Pythia 160M and 410M, 25 checkpoints each; SmolLM2 135M, 8 checkpoints):**

- **Pythia does not reach the three phases directly.** The profile goes through five stages, at almost the same steps in both sizes:
  - I: a random walk;
  - II: an early exponential profile written by the MLPs;
  - III: a return near the random walk;
  - IV: the three phases with a fast end, as in `stat/`;
  - V: a final drop of the fast end and of the coherence.
- **The three phases of `stat/` settle in stage IV** (from ~8B tokens); stage II reaches a slow middle only briefly, with moving breakpoints. There, the end phase starts at a fixed block (0.67 and 0.625 of the depth), its rate grows steadily, attention carries most of the growth along x̂_t, and the common components of consecutive blocks point the same way (cos up to 0.72).
- **SmolLM2 is in stage IV at every published checkpoint** (250B–2T tokens), with the same attention-dominated split of the growth.

**Observed on one model and two checkpoints (Pythia-160M, steps 0 and 128):** stage II is produced by the MLP output matrices, which change by 4%. They make the component of the MLP output common to all tokens point the same way from block to block, along the residual's common direction.

**Not tested:**

- what stages III–V are made of at the level of the weights;
- whether the common direction carries token frequencies;
- whether stage V and SmolLM2's last checkpoint come from the end of the learning-rate schedule;
- whether larger Pythia models (1.4B, 2.8B) go through the same stages.

## Next

- **Pythia 1.4B and 2.8B on Colab**, to test whether the stages depend on size.
- **The swap experiment across stage boundaries** (steps 512 → 3000 → 8000, and 66000 → 143000), to find which weights end stage II and which build stage IV.
- **The dense checkpoints between steps 1000 and 8000** (`--revisions all`), to time the transition from stage III to stage IV more precisely.

## Reproduce

```bash
bash scripts/run_mps.sh prenorm-training --suite pythia-160m --out runs/<dir>       # or --device cuda on Colab
bash scripts/run_mps.sh prenorm-training-report --run-dirs runs/<pythia-160m> runs/<pythia-410m> runs/<smollm2-135m>
bash scripts/run_mps.sh python training/exploration/swap_components.py <work dir>   # downloads steps 0 and 128
```

The per-token arrays (`runs/`) are not versioned.
