# Certainty: how the next-token distribution forms through depth

The earlier pages measured the residual stream itself: its norm ([stat/](../stat/README.md)), its geometry ([collapse/](../collapse/README.md)) and its gradients ([backward/](../backward/README.md)). This page asks **what the model would predict if it stopped at each layer**, and **when it becomes certain**. It covers all 20 models, on the same 64 WikiText texts, at 8 randomly chosen positions per text (512 positions per model).

**The tool is the logit lens.** At every block boundary, the model's own final normalisation and output layer are applied to the token vector. This turns the vector into a full probability distribution over the vocabulary (temperature 1, nothing truncated), as if the remaining blocks were skipped. At the last boundary it is exactly the model's real output; this was checked on every position.

> ### Main findings
>
> 1. **The right answer appears late.** The lens finds the observed next token at half the final rate only at 60%–96% of the depth (median 87%). The distribution is half-way to its final shape at 64%–96%.
> 2. **It forms during the last, fast phase of norm growth.** Accuracy rises faster in that phase than in the middle one in 19 of 20 models. The half-way point comes after the start of that phase in 16 of 20 models; the exceptions are gpt2, gpt2-medium, gpt2-large, gpt2-xl, where the prediction builds up through the middle of the network.
> 3. **Certainty is not monotone in depth.**
>    - **Layer 0 copies.** In the 17 models whose output layer is the transposed input embedding, layer 0 just reads back the current token with near-certainty.
>    - **The middle is uncertain.** The middle layers spread the probability widely.
>    - **The last block hedges.** It lowers the confidence in the top token in 19 of 20 models while keeping or raising accuracy in 20 of 20: it turns down an over-confident prediction.
> 4. **A token's norm does not tell how certain its prediction is.** Within a layer, the correlation between norm and certainty is weak and its sign is inconsistent: clearly positive in 10 models, clearly negative in 9. Norm and certainty are linked through *depth*: both change most in the last phase. They are not linked token by token.
> 5. **Depth.** In GPT-2, the only family spanning a wide range of depths (12 to 48 layers), the right answer appears at a roughly fixed *fraction* of the depth, not at a fixed number of layers before the end. In the other families, the depths are too close together to tell the two apart.

## Contents

1. [How the distribution concentrates](#1-how-the-distribution-concentrates)
2. [Confidence, uncertainty and the right answer](#2-confidence-uncertainty-and-the-right-answer)
3. [Certainty and norm on the same axis](#3-certainty-and-norm-on-the-same-axis)
4. [The three norm phases](#4-the-three-norm-phases)
5. [When, relative to the norm phases?](#5-when-relative-to-the-norm-phases)
6. [Depth](#6-depth)
7. [The last block](#7-the-last-block)
8. [Token by token: does a larger norm mean more certainty?](#8-token-by-token-does-a-larger-norm-mean-more-certainty)
9. [Model by model](#9-model-by-model)

## The quantities, in plain words

| Name | Definition | Meaning |
|---|---|---|
| top-token probability | largest probability of the lens distribution | how confident the lens is (whatever it predicts) |
| entropy | −Σ p log p over the vocabulary, in nats | how many tokens remain plausible: e^entropy is an effective number of candidates |
| accuracy | share of positions where the lens's top token is the token that actually comes next | whether the lens predicts the **right** token |
| JS divergence to the final | Jensen–Shannon divergence between the lens distribution and the model's output (0 to ln 2 ≈ 0.69) | how close the prediction is to the final one |
| copying | share of positions where the top token is the *current* token | a trivial "prediction" of the input |
| norm | RMS of the token vector at that boundary, same positions | as in the other pages |

## 1. How the distribution concentrates

![Probability mass](figures/probability_mass.png)

**How to read it.**

- **One panel per model.** The x-axis is the depth.
- **The coloured bands stack the probability mass of the most likely tokens.** Dark blue is the single most likely token, light blue ranks 2–5, orange ranks 6–20, and grey all the rest of the vocabulary.
- **Ranks are recomputed at every layer,** so the identity of the top token can change along the way.
- **Reading it.** Mostly grey means the prediction is spread over thousands of tokens. A thick dark band means one token dominates.

**What we see.**

- **The left edge is copying.** In the 17 models with a tied output layer, layer 0 puts nearly all the mass on one token: the current token, read back (section 2).
- **The middle is diffuse.** At mid-depth the 20 most likely tokens hold 4%–100% of the mass. In 9 models it is under half (gpt2-large, gpt2-xl, Qwen2.5-0.5B, Qwen3-4B, Qwen3.5-0.8B, Qwen3.5-2B, Qwen3.5-4B, Qwen3.5-9B *, Mistral-7B-v0.3 *): the middle layers are not yet expressed in the output vocabulary.
- **The mass concentrates in the last part of the network.** Before the last block the top 20 tokens hold 66%–96%.
- **The last block spreads the mass again a little** (the step down at the right edge; section 7).

## 2. Confidence, uncertainty and the right answer

![Confidence](figures/confidence_by_family.png)

![Entropy](figures/entropy_by_family.png)

![Convergence](figures/convergence_by_family.png)

![Copying control](figures/copying_by_family.png)

**How to read them.**

- **Panels and lines.** One panel per family and one line per model. The shaded band is a 95% interval from resampling whole texts.
- **Confidence:** the mean top-token probability.
- **Entropy:** in nats. 0 means one certain token; ln(vocabulary size), about 11 to 12, would be uniform.
- **Convergence:** the JS divergence to the final output. It is 0 at the last layer by construction.
- **Copying:** the share of positions where the lens predicts the current token instead of the next one.

**What we see.**

- **Layer 0 is copying, not knowledge.** In 17 models the output layer is the transposed input embedding, so at layer 0 the lens reads back the current token: low entropy, high "confidence", high copying rate, and almost no correct next-token predictions. The 3 models with a separate output layer (Qwen2.5-7B *, Qwen3.5-9B *, Mistral-7B-v0.3 *) start instead with high entropy.
- **The middle of the network is uncertain.** Leaving out layer 0 and the last block, entropy is highest in the first 60% of the depth in 17 of 20 models, and the confidence is lowest there.
- **Then the prediction forms.** Entropy falls and confidence rises, mostly in the last third. The JS divergence stays near its maximum for most of the depth and is halved only at 64%–96% of the depth.
- **The last block raises entropy again** (the hook at the right end of the entropy curves; section 7).

## 3. Certainty and norm on the same axis

![Overlay](figures/certainty_and_norm.png)

**How to read it.**

- **Two curves per model,** same colour.
- **Solid:** the accuracy of the lens, as a percentage of the model's final accuracy. 50% means the lens already finds the right token half as often as the full model.
- **Dashed:** the share of the norm growth already done, on a log scale from block 1 to the output.
- **Same x-axis for both,** so a solid curve to the right of the dashed one means the right answer comes after most of the norm growth.

**What we see.**

- **The norm grows steadily; the right answer arrives late.** Half of the norm growth is done at 33%–84% of the depth, but half of the accuracy only at 60%–96%.
- **Accuracy stays near zero for a long time,** then rises steeply, while the norm is in its last, fast phase.
- **GPT-2 is the exception.** Its accuracy rises earlier and more gradually.

## 4. The three norm phases

![Phases](figures/certainty_by_norm_phase.png)

**How to read it.**

- **The phases.** [stat/](../stat/README.md) splits each model's norm growth into three phases: early (fast), middle (slow) and late (fast).
- **What is plotted.** In each phase, we fit a straight line to the accuracy (left) and to the entropy (right), and plot its slope per 10% of the depth.
- **Lines.** One line per model; black is the median.

**What we see.**

- **Accuracy is gained in the late phase.** Its slope there is larger than in the middle phase in 19 of 20 models (median 8.3 points per 10% of depth, against 0.4 in the middle).
- **Entropy gives a mixed picture.** It falls faster in the late phase than in the middle in only 11 of 20. Some models are already fairly concentrated in the middle (SmolLM2), and in GPT-2 entropy rises again in the late layers.

## 5. When, relative to the norm phases?

![Emergence](figures/emergence_vs_norm_phase.png)

**How to read it.**

- **One dot per model.**
- **x:** where the last fast norm phase starts (τ2/L, from [stat/](../stat/README.md)).
- **y:** the depth where the right answer reaches half its final rate (left), or where the distribution is half-way to its final shape (right).
- **Above the dotted diagonal** means after the start of the last norm phase.

**What we see.**

- **Most dots are above the diagonal:** 16 of 20 (accuracy) and 17 of 20 (convergence). The prediction forms during the last norm phase.
- **The exceptions are GPT-2 models:** gpt2, gpt2-medium, gpt2-large, gpt2-xl for accuracy, and gpt2-medium, gpt2-large, gpt2-xl for convergence. GPT-2's last norm phase starts very late (75%–90% of the depth), after its prediction has mostly formed.
- **The across-model correlation is negative** (r = -0.79), but only because of the GPT-2 family. In the other families, the half-way point sits at 80%–96% of the depth, whatever τ2.

## 6. Depth

![Depth](figures/emergence_depth.png)

**How to read it.**

- **x** is the number of layers L; **y** is the layer where the right answer reaches half its rate (left) or where the distribution is half-way to its final shape (right).
- **Blue line:** emergence at a fixed *fraction* of the depth.
- **Dashed orange line:** emergence at a fixed *number of layers before the end*.
- **The legend** gives each line's typical error, in layers.

**What we see.**

- **Over all models, the fixed fraction fits a little better.** Its error is 3.3 layers against 3.8 for accuracy, and 2.8 against 3.2 for convergence.
- **The difference comes from GPT-2,** the only family that spans 12 to 48 layers. There the right answer appears at layer 9, 14, 22, 32 for L = 12, 24, 36, 48: a nearly constant fraction, while the distance to the end grows from 3 to 16 layers.
- **The other families can't tell the two lines apart.** They span only 24 to 36 layers, and both lines fit them equally well.

## 7. The last block

![Last block](figures/last_block.png)

**How to read it.** For each model, the change of the confidence (orange) and of the accuracy (blue) across the last block, in percentage points.

**What we see.**

- **Less confident, not less accurate.** The last block lowers the confidence in 19 of 20 models (by 1–26 points) and keeps or raises the accuracy in 20 of 20. Entropy rises across it in 15 of 20.
- **The prediction is kept but hedged.** The last block keeps or improves the right answer and spreads probability onto the alternatives. Models are known to have components that regulate the confidence of the output, such as "entropy neurons" in the last layer (Stolfo et al., 2024, *Confidence Regulation Neurons in Language Models*). This measurement is consistent with that picture.
- **Caveat.** The lens before the last block is not what the model actually outputs: it applies the final norm to a vector the model never sends to it. "Confidence before the last block" is a property of the lens.

## 8. Token by token: does a larger norm mean more certainty?

![Norm correlations](figures/norm_certainty_correlations.png)

![Stable choices](figures/stabilization_by_family.png)

**How to read it.**

- **Each row is a model; each dot is a correlation** between log(norm) and certainty (1 − entropy/log V) over the sampled positions, with a 95% interval from resampling whole texts.
- **The four panels remove more and more of the depth effect,** from left to right:
  - all layers pooled;
  - within each layer;
  - within layer and after removing each token's mean;
  - changes from one layer to the next.
- **The second figure** shows the share of positions whose top token no longer changes until the output.

**What we see.**

- **Pooled over layers,** the correlation mostly reflects that both quantities change with depth.
- **Within a layer, it is small and of both signs:** clearly positive in 10 models, clearly negative in 9, ranging over -0.25 to 0.26. Among tokens at the same depth, a larger norm does not mean a more certain prediction.
- **The final choice is settled very late.** The median position keeps changing its top token until 86%–100% of the depth. For some models the last block still changes the top token of more than half of the positions (a stable layer of 100%).

## 9. Model by model

Each model has a six-panel sheet:

- entropy;
- confidence, accuracy and agreement with the final choice;
- the norm;
- the JS divergence to the final distribution;
- one example context, following the final top 5 candidates and the observed token;
- the within-layer norm–certainty correlation at every layer.

| Model | L | Right token at half rate | Half-way to final | Last norm phase from | Entropy before → after last block | Confidence (top-1) at the output | Accuracy at the output | Within-layer r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [gpt2](figures/openai-community__gpt2.png) | 12 | 73% | 85% | 75% | 1.79 → 3.97 | 32% | 36% | -0.07 |
| [gpt2-medium](figures/openai-community__gpt2-medium.png) | 24 | 60% | 80% | 88% | 2.65 → 3.63 | 36% | 36% | -0.08 |
| [gpt2-large](figures/openai-community__gpt2-large.png) | 36 | 62% | 64% | 83% | 3.17 → 3.26 | 39% | 37% | 0.13 |
| [gpt2-xl](figures/openai-community__gpt2-xl.png) | 48 | 67% | 74% | 90% | 2.94 → 3.12 | 41% | 38% | 0.10 |
| [SmolLM2-135M](figures/HuggingFaceTB__SmolLM2-135M.png) | 30 | 86% | 94% | 63% | 2.22 → 3.20 | 39% | 38% | -0.06 |
| [SmolLM2-360M](figures/HuggingFaceTB__SmolLM2-360M.png) | 32 | 87% | 90% | 69% | 2.69 → 2.94 | 42% | 42% | -0.25 |
| [SmolLM2-1.7B](figures/HuggingFaceTB__SmolLM2-1.7B.png) | 24 | 91% | 94% | 62% | 2.27 → 2.59 | 46% | 46% | -0.19 |
| [SmolLM3-3B](figures/HuggingFaceTB__SmolLM3-3B-Base.png) | 36 | 96% | 96% | 53% | 1.29 → 2.59 | 46% | 47% | 0.06 |
| [Qwen2.5-0.5B](figures/Qwen__Qwen2.5-0.5B.png) | 24 | 89% | 92% | 62% | 3.56 → 2.93 | 43% | 40% | -0.14 |
| [Qwen2.5-1.5B](figures/Qwen__Qwen2.5-1.5B.png) | 28 | 86% | 90% | 68% | 1.93 → 2.49 | 48% | 47% | -0.18 |
| [Qwen2.5-3B](figures/Qwen__Qwen2.5-3B.png) | 36 | 91% | 93% | 75% | 1.80 → 2.30 | 50% | 47% | -0.10 |
| [Qwen2.5-7B *](figures/Qwen__Qwen2.5-7B.png) | 28 | 91% | 94% | 68% | 2.42 → 2.30 | 50% | 46% | -0.14 |
| [Qwen3-0.6B](figures/Qwen__Qwen3-0.6B-Base.png) | 28 | 80% | 81% | 57% | 2.04 → 2.95 | 42% | 41% | 0.06 |
| [Qwen3-1.7B](figures/Qwen__Qwen3-1.7B-Base.png) | 28 | 81% | 86% | 79% | 1.76 → 2.61 | 46% | 46% | 0.09 |
| [Qwen3-4B](figures/Qwen__Qwen3-4B-Base.png) | 36 | 88% | 90% | 58% | 1.58 → 2.35 | 50% | 47% | 0.18 |
| [Qwen3.5-0.8B](figures/Qwen__Qwen3.5-0.8B-Base.png) | 24 | 92% | 96% | 50% | 4.40 → 3.13 | 39% | 36% | 0.05 |
| [Qwen3.5-2B](figures/Qwen__Qwen3.5-2B-Base.png) | 24 | 87% | 92% | 50% | 3.01 → 2.86 | 43% | 41% | 0.16 |
| [Qwen3.5-4B](figures/Qwen__Qwen3.5-4B-Base.png) | 32 | 92% | 95% | 53% | 3.52 → 2.62 | 45% | 44% | 0.26 |
| [Qwen3.5-9B *](figures/Qwen__Qwen3.5-9B-Base.png) | 32 | 89% | 91% | 53% | 1.37 → 2.40 | 48% | 46% | 0.19 |
| [Mistral-7B-v0.3 *](figures/mistralai__Mistral-7B-v0.3.png) | 32 | 83% | 86% | 72% | 2.02 → 2.25 | 51% | 51% | 0.07 |

\* bfloat16 models.

## Measurement and caveats

- **Boundaries.** Layer 0 is the input of the first block; layer L is the input of the final normalisation, whose lens equals the model's output (maximum logit error 1.3e-05).
- **Distributions.** Every intermediate distribution is softmax(output_head(final_norm(x))) with the frozen final norm (gains, bias, epsilon), at temperature 1, without top-k or top-p. These are exact distributions at the sampled contexts, not sampled tokens.
- **Positions.** They are drawn uniformly without replacement from positions 1 to T−2 (seed = config seed + text index), and are the same at every layer. Prefixes are the real texts (teacher forcing), with up to 512 tokens of context.
- **The logit lens is a diagnostic, not the model's belief.** Intermediate vectors are not trained to be read by the output layer, so early layers can carry information the lens cannot see. A trained "tuned lens" reads them better (Belrose et al., 2023, *Eliciting Latent Predictions from Transformers with the Tuned Lens*). Early-layer numbers are therefore lower bounds on what the model "knows".
- **Intervals.** Curves weight every text equally. Intervals come from 500 resamples of whole texts (seed 2107) and are descriptive.
- **Norms.** The norms are those of the same positions. `norm_alignment.csv` checks them against the forward runs of the other pages (relative error < 1e-5 for every model).
- **bfloat16.** The bfloat16 models (\*) passed the forward-norm validation on float32 proxies. The certainty measures were not separately validated.
- **Not comparable across families.** Models differ in tokenizer, width, data and training as well as depth. Entropies and accuracies are per token of each model's own tokenizer.

## Reproduce

```bash
.venv/bin/prenorm-certainty --all-local                    # all 20 models, one fresh process each
.venv/bin/prenorm-certainty-report --run-dir runs/20261023-114207_certainty_all_local_c37963
.venv/bin/prenorm-certainty --config configs/ref_gpt2.yaml --corpus code   # one profile, another corpus
```

Raw run (local, not versioned): each model has `certainty.npz` (every metric at every boundary and position), `samples.jsonl` (the exact positions), `manifest.json` and `sites.json`. Tables: `summary.csv` (one row per model, including the emergence depths and phase slopes), `curves.csv` (every plotted curve with its interval) and `norm_alignment.csv`.

