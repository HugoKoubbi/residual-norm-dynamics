# How much does each layer change the residual? (Figure 2 of Csordás et al., 2025)

This page reproduces Figure 2 of Csordás, Manning and Potts, “Do Language Models Use Their Depth Efficiently?”, NeurIPS 2025 ([paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/eae3af0f5868f0a2eceb74208966d55b-Paper-Conference.pdf)) on the 20 models of this repository. The paper shows it for Llama 3.1 70B on 10 GSM8K problems. For every block l, with residual h_l, attention output a_l and MLP output m_l (h_{l+1} = h_l + a_l + m_l), it plots:

- **(a) the relative contribution:** ‖a_l‖/‖h_l‖, ‖m_l‖/‖h_l + a_l‖ and ‖a_l + m_l‖/‖h_l‖, mean over tokens;
- **(b) the cosine** between each output and the residual it is added to: cos(a_l, h_l), cos(m_l, h_l + a_l), cos(a_l + m_l, h_l). Negative means the layer erases part of the residual, positive that it strengthens what is already there, zero that it writes something new.

The paper finds that (a) drops sharply near the middle of the network, except for an increase in the last few layers, and that (b) changes from negative (“erasing”) in the first half to positive (“strengthening”) after the middle, at the same depth as the drop.

**How it is computed here.** From the saved per-token arrays, without running a model: the norms of the residual before each attention (or mixer) and before each MLP, and the squared norm of each step. The cosine follows from norms alone, cos(u, x) = (‖x + u‖² − ‖x‖² − ‖u‖²) / (2‖x‖‖u‖). Checked against the direct computation on GPT-2: the largest error is 1.3e-4. Means are over all tokens of the 64 WikiText texts, position 0 included, as in the paper (our texts have no BOS token, so position 0 is the first word).

> ### Main findings
>
> 1. **(a) The middle drop is rare.** A drop by ≥ 1.5× near the middle (two-segment fit, relative depth 0.35–0.75) appears in 2 of 20 models (SmolLM3 3.1B, Mistral 7.2B). In the others the relative contribution falls over the first blocks and then stays flat: second half / first half = 0.65–1.30 (medians over the blocks).
> 2. **(a) The last block contributes more** (at least 1.5× the second-half median) in 17 of 20 models, as in the paper.
> 3. **(b) The cosine is higher in the second half in 19 of 20 models**; the two-segment fit puts an upward change at relative depth 0.45–0.80 in 17 of 20. The negative “erasing” first half of the paper appears in 7 of 20 models (SmolLM3 3.1B, Qwen2.5 494M, Qwen2.5 1.5B, Qwen2.5 3.1B, Qwen3.5 752M, Qwen3.5 1.9B, Qwen3.5 4.2B); in the others the first half is already positive, only less so.
> 4. **The cosine change sits where the late norm growth of stat/ starts.** The change is within 0.1 of τ2/L in 13 of 20 models. Over the quarter of the depth before τ2 and the blocks after it, the cosine is higher after τ2 in 20 of 20 models and the relative contribution in 17 of 20. Since a block multiplies a token's norm by √(1 + 2rc + r²), with r = ‖a_l + m_l‖/‖h_l‖ and c the cosine, both raise the growth; the cosine rises in every model.
> 5. **The last block erases.** Its cosine is negative in 15 of 20 models: the last block removes part of the residual just before the final norm.

## 1. Figure 2, for the largest model of each family

![largest](figures/fig2_largest.png)

**How to read it.**

- **Rows.** The largest model of each family; the 20 models each have their own figure (list at the end).
- **Left, (a).** For every block (x axis, 0 = first), the size of what the attention (blue), the MLP (orange) and the whole block (green) add to the residual, relative to the residual. Mean over tokens. 0.5 means the block adds a vector half as long as the residual.
- **Right, (b).** The cosine between what is added and the residual. Below 0: the block removes part of what is there; above 0: it reinforces it.
- **Bars** start from 0 and are not stacked, as in the paper; the shortest bar of each block is drawn in front so that all three stay visible. Bars taller than the axis are clipped and labelled.

**What we see.**

- **Block 0 is the tallest bar of (a)** in 19 of 20 models (‖a_0 + m_0‖/‖h_0‖ = 1.0–36.2; clipped), because the embedding norm is small. The paper's first bar is also the tallest.
- **A spike from the huge token.** The block that creates the huge first token ([huge/](../huge/README.md)) multiplies that token's norm by up to a few hundred. Its 64 tokens out of about 11,000 raise the mean by up to 2.1 (Qwen3 596M). Without position 0, the cosines change by at most 0.010.
- **Block 0 writes something new:** |cos| < 0.15 in 17 of 20 models, as in the paper (“near-zero cosine similarity”). The exceptions are SmolLM3 3.1B, Qwen3.5 752M, Qwen3.5 1.9B, where block 0 partly erases the embedding.

## 2. Relative contribution through depth, all models

![relative](figures/relative_by_depth.png)

**How to read it.**

- **Lines.** ‖a_l + m_l‖/‖h_l‖ (the green bars of (a)), one line per model, against l/L, from block 1 on. Log scale.
- **Diamonds.** The block at τ2/L, where [stat/](../stat/README.md) places the start of the late phase of norm growth.

**What we see.**

- **Early decline, then a plateau.** The two-segment fit places the largest change in the first third in 11 models (GPT-2 774M, GPT-2 1.6B, SmolLM2 135M, SmolLM2 362M, SmolLM2 1.7B, Qwen2.5 494M, Qwen2.5 1.5B, Qwen2.5 7.6B, Qwen3 596M, Qwen3 1.7B, Qwen3 4B), not in the middle.
- **A middle drop** like the paper's only in SmolLM3 3.1B, Mistral 7.2B (×1.6 at l/L = 0.67, ×1.7 at l/L = 0.62).
- **Last block.** Up in 17 of 20 models.

## 3. Cosine through depth, all models

![cosine](figures/cosine_by_depth.png)

**How to read it.**

- **Lines.** cos(a_l + m_l, h_l) (the green bars of (b)), one line per model, against l/L. Dashed: 0.
- **Diamonds.** The block at τ2/L of stat/.

**What we see.**

- **Higher in the second half** in 19 of 20 models: mean over the first half -0.21 to +0.27, over the second half 0.02–0.39.
- **The last block writes against the residual** (negative cosine) in 15 of 20 models (-0.42 to -0.01).
- **Erasing first, then strengthening** (negative, then positive) in SmolLM3 3.1B, Qwen2.5 494M, Qwen2.5 1.5B, Qwen2.5 3.1B, Qwen3.5 752M, Qwen3.5 1.9B, Qwen3.5 4.2B. This is the paper's picture; it is clearest in Qwen2.5 and Qwen3.5.
- **Where it changes:** relative depth 0.08–0.75. The fit picks an early change, not a rise, in GPT-2 774M, GPT-2 1.6B, Qwen3.5 9B.

## 4. The cosine change and the norm phases

![phase](figures/phase_change.png)

**How to read it.**

- **One point per model.** x: τ2/L from stat/, the start of the late phase of growth of the median norm. y: where the whole-block cosine changes level.
- **Dashed line:** y = x. Grey band: within 0.1.

**What we see.**

- **Close to the diagonal** in 13 of 20 models (SmolLM2 135M, SmolLM2 362M, SmolLM2 1.7B, SmolLM3 3.1B, Qwen2.5 494M, Qwen2.5 1.5B, Qwen2.5 3.1B, Qwen2.5 7.6B, Qwen3 596M, Qwen3 4B, Qwen3.5 752M, Qwen3.5 1.9B, Qwen3.5 4.2B).
- **Why they should match.** A block multiplies a token's norm by √(1 + 2rc + r²). The faster growth after τ2 needs a larger r or a larger c. The cosine is higher after τ2 in 20 of 20 models; the relative contribution is higher in 17 of 20 (lower in SmolLM3 3.1B, Qwen3 1.7B, Mistral 7.2B). Both feed the late growth; the cosine part is the paper's “strengthening existing features”. We have not separated their shares, because the growth of the median token (stat/) is not a function of the mean r and c.

## Caveats

- **Different data and models.** WikiText instead of GSM8K, 20 models of 124M–9B parameters instead of Llama 3.1 70B (80 layers). The middle drop of (a) may need a deeper or larger model; Mistral 7.2B, the closest to Llama here, shows it.
- **Means over tokens**, as in the paper. Means of ratios are sensitive to single tokens with a tiny residual (block 0) or a huge one (the first token); the per-layer CSV also has every mean without position 0.
- **Qwen3.5** has a linear-attention mixer (Gated DeltaNet) in 3 of every 4 blocks; “attention” there means the mixer.
- **The two-segment fits** give one change point per curve; a curve with two changes (fall, then rise) gets the larger one.

## All models

- [GPT-2 124M](figures/models/fig2_gpt2.png)
- [GPT-2 355M](figures/models/fig2_gpt2-medium.png)
- [GPT-2 774M](figures/models/fig2_gpt2-large.png)
- [GPT-2 1.6B](figures/models/fig2_gpt2-xl.png)
- [SmolLM2 135M](figures/models/fig2_SmolLM2-135M.png)
- [SmolLM2 362M](figures/models/fig2_SmolLM2-360M.png)
- [SmolLM2 1.7B](figures/models/fig2_SmolLM2-1.7B.png)
- [SmolLM3 3.1B](figures/models/fig2_SmolLM3-3B-Base.png)
- [Qwen2.5 494M](figures/models/fig2_Qwen2.5-0.5B.png)
- [Qwen2.5 1.5B](figures/models/fig2_Qwen2.5-1.5B.png)
- [Qwen2.5 3.1B](figures/models/fig2_Qwen2.5-3B.png)
- [Qwen2.5 7.6B](figures/models/fig2_Qwen2.5-7B.png)
- [Qwen3 596M](figures/models/fig2_Qwen3-0.6B-Base.png)
- [Qwen3 1.7B](figures/models/fig2_Qwen3-1.7B-Base.png)
- [Qwen3 4B](figures/models/fig2_Qwen3-4B-Base.png)
- [Qwen3.5 752M](figures/models/fig2_Qwen3.5-0.8B-Base.png)
- [Qwen3.5 1.9B](figures/models/fig2_Qwen3.5-2B-Base.png)
- [Qwen3.5 4.2B](figures/models/fig2_Qwen3.5-4B-Base.png)
- [Qwen3.5 9B](figures/models/fig2_Qwen3.5-9B-Base.png)
- [Mistral 7.2B](figures/models/fig2_Mistral-7B-v0.3.png)

## Data

- `contributions_by_layer.csv`: the six quantities of Figure 2 per model and block, with and without position 0.
- `contributions_summary.csv`: per model, the block-0 values, the half medians and means, the two-segment change points, τ2/L of stat/, and the means before and after τ2.
- Reproduce with `prenorm-contributions` (reads the saved per-token arrays; about 15 s, no model run).
