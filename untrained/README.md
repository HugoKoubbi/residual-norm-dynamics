# Trained against untrained: which norm patterns come from training?

Every page on norms in this repository measures trained checkpoints. Some of their patterns could come from the architecture alone (residual connections, normalisation, depth) rather than from training. To separate the two, the 13 architectures with at most 2B parameters were also built **with random weights** and measured exactly the same way.

**The untrained networks.** Same configuration and tokenizer as each checkpoint; the weights are drawn by Transformers' own initialisation for that class (`_init_weights`: normal with standard deviation `config.initializer_range`, 0.02 for most of these models; GPT-2 also scales its output projections by 1/√(2L)); seed 0. Same 64 WikiText texts, float32 on MPS, all three sites (`configs/untrained.yaml`).

**What to expect at initialisation.** In a pre-norm block, x_{t+1} = x_t + f(Norm(x_t)): the input of f is normalised, so the size of the update does not depend on ‖x_t‖, and with random weights its direction is unrelated to x_t (cosine ≈ 0). Then ‖x_{t+1}‖² ≈ ‖x_t‖² + ‖f‖², so ‖x_t‖² grows linearly in t: a **random walk**, ‖x_t‖ ∝ √t, with relative updates shrinking like 1/√t.

> ### Main findings
>
> 1. **Untrained networks grow like a random walk; trained ones in exponential phases.** At initialisation ‖x_t‖² is close to linear in t: the random walk ‖x_t‖² = α + βt has R² = 0.905–1.000 (≥ 0.98 in 11 of 13), and with 2 parameters against 6 it beats the three phases of stat/ on AICc in 6 of 13 (difference -144 to +84). After training it fails: R² -0.82 to +0.47, and the three phases win by 20–306 in every architecture.
> 2. **Training makes the norm grow much more.** From block 2 to block L−1 the median norm grows ×3.9–137.2 in the trained checkpoints and ×2.50–6.08 at initialisation. The untrained norms are flatter, not always smaller: at mid-depth they exceed the trained ones in 5 of 13 architectures (Qwen2.5 494M, Qwen2.5 1.5B, Qwen3 596M, Qwen3.5 752M, Qwen3.5 1.9B).
> 3. **The three phases are learned.** Fitted to the untrained curves, the three phases slow down monotonically (λ1 > λ2 > λ3) in 13 of 13 architectures, as a random walk does. After training the end is faster than the middle in 12 of 13, and the middle is the slowest phase in 10 of 13.
> 4. **At initialisation the blocks write orthogonally to the residual.** The mean cosine between a block's update and the residual is -0.005 to +0.003 (never beyond ±0.05 at any block), against -0.03 to +0.30 after training. The relative update shrinks with depth like l^{-0.51} (median; −0.5 for a random walk); after training the slope is -0.35 to +0.40.
> 5. **Norms are concentrated at initialisation.** Var/E² across tokens is 1.3–7.3 times the value for random Gaussian vectors, against 10–69 times after training.
> 6. **No huge tokens at initialisation.** The untrained networks have 0 huge tokens; the first token peaks at 1.1–2.2 times the median, against 4–493 in the trained checkpoints (11 of 13 have huge tokens).
> 7. **A prompt effect exists without training,** except in Qwen3.5. In the 11 softmax-attention architectures the per-prompt norm curves differ by 1.8–25.3 times the shuffled-prompt level at initialisation (significant at 87–100% of the middle layers), more than after training in 8 of them (trained: 1.8–5.6). The untrained Qwen3.5 models show none (0.9–1.0, significant at 0–4%). So the prompt effect of prompts/ is not by itself a sign of learned processing.

**Every figure of the norm pages, redrawn untrained.** The figures below summarise the comparison. The figures of each page, drawn by that page's own code for the trained and the untrained networks with shared axes, are in [`stat/`](stat/README.md), [`contributions/`](contributions/README.md), [`spread/`](spread/README.md), [`huge/`](huge/README.md) and [`prompts/`](prompts/README.md) of this folder (`prenorm-untrained-pages`).

## 1. The norm curves

![norms](figures/norm_curves.png)

**How to read it.**

- **Panels.** One per family, one colour per size.
- **Solid:** the trained checkpoint (the curve of stat/). **Dashed:** the same architecture with random weights.
- **Axes.** Relative depth t/L; median norm over tokens, log scale.

**What we see.**

- **Flatter at initialisation.** The untrained norms grow ×2.50–6.08 from block 2 to L−1, the trained ones ×3.9–137.2.
- **Not always smaller.** The level depends on the initialisation scale and the width: at mid-depth the untrained norm is the larger one in 5 of 13 architectures (Qwen2.5 494M, Qwen2.5 1.5B, Qwen3 596M, Qwen3.5 752M, Qwen3.5 1.9B).
- **Opposite curvature.** On the log scale the untrained curves bend down everywhere (decreasing rates in 13 of 13); the trained ones bend up in the last third (end faster than middle in 12 of 13).

## 2. Random walk or exponential phases?

![growth](figures/growth_law.png)

**How to read it.**

- **(a, b)** ‖x_t‖² of the median token against depth, both rescaled to [0, 1] between block 2 and block L−1. A random walk is the dotted diagonal; exponential growth bends below it.
- **(c)** For each architecture, the AICc of the random walk minus that of the three phases (lower AICc is better; AICc penalises the three phases for their 6 parameters against 2). Filled: trained; open: untrained.

**What we see.**

- **Untrained: on the diagonal.** R² of the random walk 0.905–1.000; it wins on AICc in 6 of 13 architectures.
- **Trained: far below it,** the late growth dominates. R² of the random walk -0.82 to 0.47, of the three phases 0.996–0.999.
- **Three phases fit everything,** also the untrained curves (R² 0.997–0.999): with 6 parameters they can follow a √t curve too. What separates the two cases is the shape of the phases: at initialisation they slow down one after the other (13 of 13), after training the end is fast.

## 3. What each block adds

![updates](figures/updates.png)

**How to read it.**

- **(a)** The cosine between what block l adds, a_l + m_l, and its input h_l (the green bars of [contributions/](../contributions/README.md)). **(b)** The size of that update relative to h_l, log scale.
- **Solid:** trained; **dashed:** untrained; colour = family.

**What we see.**

- **Orthogonal at initialisation.** The untrained cosines stay within ±0.05 of 0 at every block (means -0.005 to +0.003). After training they are positive on average (-0.03 to +0.30) and rise in the second half: the alignment that contributions/ links to the late norm growth is learned.
- **Relative updates shrink like a random walk at initialisation:** log-log slope against l -0.59 to -0.49 (−0.5 expected). After training: -0.35 to +0.40 (median -0.15): relative updates shrink much less with depth, and grow again near the end, as exponential growth requires.

## 4. The other per-block curves of stat/

![stat](figures/stat_curves.png)

**How to read it.** Per-block quantities of [stat/](../stat/README.md): the size of the update per dimension, how much the direction turns, the update relative to the norm, and the median cosine between x and the update. Solid: trained; dashed: untrained.

**What we see.**

- **Constant updates at initialisation.** The squared update per dimension is nearly flat with depth for the untrained networks: each block adds about the same amount, as the random walk assumes. After training it grows, fastest at the end.
- **Direction change and relative step decrease steadily at initialisation** (a growing vector turned by fixed-size updates). Trained networks keep them roughly level after the first blocks and raise them at the very end.

## 5. Model by model

![summary](figures/summary.png)

**How to read it.** One row per architecture; filled: trained, open: untrained. Five summary numbers: total growth, mean cosine between update and residual, concentration of the norms across tokens (Var/E² in units of its value for random Gaussian vectors), the first token's peak ratio (huge above 10), and the prompt effect against shuffled prompts.

**What we see.**

- **Concentration** ([spread/](../spread/README.md)): Var/E² is 1.3–7.3 × 1/(2d) at initialisation and 10–69 × after training: training spreads the token norms.
- **Huge tokens** ([huge/](../huge/README.md)): none at initialisation (first token at 1.1–2.2× the median); they are learned.
- **Prompt effect** ([prompts/](../prompts/README.md)): 1.8–25.3× chance untrained in the softmax-attention architectures, 0.9–1.0× in Qwen3.5; 1.8–5.6× trained. A plausible mechanism, not tested here: with random weights the attention is nearly uniform, so every token receives roughly the average of its context, a component shared inside a prompt and different between prompts. Qwen3.5 mixes with linear attention in 3 of 4 blocks and gates its attention output.

## Caveats

- **One initialisation.** Transformers' default `_init_weights` with seed 0. The labs may have trained with other schemes or scales (the config records only `initializer_range`); another seed changes the details, not the random-walk picture.
- **13 architectures, up to 2B parameters.** The 7 larger ones (3–9B) were not run, to keep the computer usable; adding them to `configs/untrained.yaml` measures them.
- **The comparison is per architecture,** with the same tokenizer and texts; only the weights differ.
- **Absolute levels depend on the initialisation scale** (`initializer_range`, width); shapes, cosines and ratios do not.

## Data

- `untrained_summary.csv`: per architecture and weights (trained / untrained): growth, the three-phase parameters and fit, the random-walk fit, mean cosine, slope of the relative update, concentration, huge tokens, prompt effect.
- Raw arrays (local, not versioned): `runs/*_untrained_*/models/*/token_norms.npz`, tagged `"init": {"weights": "random"}` in their manifests; every other page ignores them.
- Reproduce with `prenorm-run --config configs/untrained.yaml` (about 5 minutes), then `prenorm-untrained`.
