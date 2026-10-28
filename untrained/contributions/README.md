# How much each layer changes the residual: trained and untrained

The figures of [`contributions/`](../../contributions/README.md), drawn again by the same code for the 13 architectures that were also measured with random weights ([`untrained/`](../README.md) explains how they were built). Each pair shows **the trained checkpoints first, then the same architectures untrained**. The two figures of a pair share their axis ranges, so heights can be compared directly. The trained figures are those of `contributions/` without the 7 larger models that were not run untrained (Qwen2.5-3B, Qwen3-4B-Base, Qwen3.5-4B-Base, SmolLM3-3B-Base, Qwen2.5-7B, Qwen3.5-9B-Base, Mistral-7B-v0.3); `contributions/` explains every figure in more detail.

> ### What changes without training
>
> 1. **Untrained blocks write orthogonally to the residual.** No sublayer of any untrained network has a mean cosine with the residual beyond ±0.05 (blocks 1 to L−1); trained, the largest per model is 0.45–0.72, and the whole-layer cosine averages 0.11–0.39 over the second half.
> 2. **The relative contribution falls like 1/√l untrained.** ‖a_l + m_l‖/‖h_l‖ against the block l has a log-log slope of -0.58 to -0.49, the −0.5 of a random walk; trained -0.27 to 0.42.

## 1. Figure 2 of Csordás et al. (2025), largest model of each family

**Trained:**

![fig2_largest, trained](figures/trained/fig2_largest.png)

**Untrained:**

![fig2_largest, untrained](figures/untrained/fig2_largest.png)

**How to read it.**

- Left (a): the norm of the attention (blue), MLP (orange) and whole-layer (green) outputs relative to the residual they are added to, mean over tokens; bars start from 0 and are not stacked. Right (b): the cosine between each output and that residual. Bars taller than the axis are clipped and labelled.

**What we see.**

- **(b) is flat at 0 untrained** (|cos| ≤ 0.05 from block 1 on). Trained, the whole-layer cosine is higher in the second half than in the first in 13 of 13 models (section 3).
- **(a) decays smoothly untrained,** like 1/√l (slopes -0.58 to -0.49). The first block is large in both: ×2.6–44.9 the embedding untrained, ×2.1–36.2 trained.

## 2. Relative contribution through depth, all models

**Trained:**

![relative_by_depth, trained](figures/trained/relative_by_depth.png)

**Untrained:**

![relative_by_depth, untrained](figures/untrained/relative_by_depth.png)

**How to read it.**

- One line per model, ‖a_l + m_l‖/‖h_l‖ (mean over tokens, log scale) against l/L; block 0 is left out. Diamond: τ2/L of the three-phase fit (trained: from `stat/`; untrained: the same fit on the untrained curve).

**What we see.**

- **Untrained: a steady decay,** with a log-log slope of -0.58 to -0.49 against the block l.
- **Trained: flatter,** slopes -0.27 to 0.42; the contribution grows with depth (positive slope) in 2 of 13 models.

## 3. Cosine through depth, all models

**Trained:**

![cosine_by_depth, trained](figures/trained/cosine_by_depth.png)

**Untrained:**

![cosine_by_depth, untrained](figures/untrained/cosine_by_depth.png)

**How to read it.**

- One line per model, cos(a_l + m_l, h_l), mean over tokens, against l/L. Diamond: τ2/L as above.

**What we see.**

- **Untrained: on the zero line**, mean over the second half -0.005 to +0.006.
- **Trained:** -0.17 to +0.27 over the first half and 0.11–0.39 over the second; higher in the second half in 13 of 13 models.

## 4. Where the cosine changes, and where the late norm growth starts

**Trained:**

![phase_change, trained](figures/trained/phase_change.png)

**Untrained:**

![phase_change, untrained](figures/untrained/phase_change.png)

**How to read it.**

- One point per model. x: τ2/L of the three-phase fit of the median norm; y: where a two-segment fit of the whole-layer cosine puts its change. Dashed: y = x; grey band: within 0.1.

**What we see.**

- **Untrained the points carry no information.** The cosine has no level to change: the two segments differ by -0.012 to +0.017, so the change point lands anywhere (0.11–0.89 of the depth); and τ2 is the breakpoint of a fit to a smoothly bending curve ([`stat/` pairs](../stat/README.md), section 1).
- **Trained** the two segments differ by -0.37 to +0.37, with the change at 0.08–0.75 of the depth.

## Every model

Figure 2 of the paper for each architecture, trained and untrained (same layout as section 1; the two figures of a pair do not share their axes).

| Model | Trained | Untrained |
|---|---|---|
| GPT-2 124M | [png](figures/trained/models/fig2_gpt2.png) | [png](figures/untrained/models/fig2_gpt2.png) |
| GPT-2 355M | [png](figures/trained/models/fig2_gpt2-medium.png) | [png](figures/untrained/models/fig2_gpt2-medium.png) |
| GPT-2 774M | [png](figures/trained/models/fig2_gpt2-large.png) | [png](figures/untrained/models/fig2_gpt2-large.png) |
| GPT-2 1.6B | [png](figures/trained/models/fig2_gpt2-xl.png) | [png](figures/untrained/models/fig2_gpt2-xl.png) |
| SmolLM2 135M | [png](figures/trained/models/fig2_SmolLM2-135M.png) | [png](figures/untrained/models/fig2_SmolLM2-135M.png) |
| SmolLM2 362M | [png](figures/trained/models/fig2_SmolLM2-360M.png) | [png](figures/untrained/models/fig2_SmolLM2-360M.png) |
| SmolLM2 1.7B | [png](figures/trained/models/fig2_SmolLM2-1.7B.png) | [png](figures/untrained/models/fig2_SmolLM2-1.7B.png) |
| Qwen2.5 494M | [png](figures/trained/models/fig2_Qwen2.5-0.5B.png) | [png](figures/untrained/models/fig2_Qwen2.5-0.5B.png) |
| Qwen2.5 1.5B | [png](figures/trained/models/fig2_Qwen2.5-1.5B.png) | [png](figures/untrained/models/fig2_Qwen2.5-1.5B.png) |
| Qwen3 596M | [png](figures/trained/models/fig2_Qwen3-0.6B-Base.png) | [png](figures/untrained/models/fig2_Qwen3-0.6B-Base.png) |
| Qwen3 1.7B | [png](figures/trained/models/fig2_Qwen3-1.7B-Base.png) | [png](figures/untrained/models/fig2_Qwen3-1.7B-Base.png) |
| Qwen3.5 752M | [png](figures/trained/models/fig2_Qwen3.5-0.8B-Base.png) | [png](figures/untrained/models/fig2_Qwen3.5-0.8B-Base.png) |
| Qwen3.5 1.9B | [png](figures/trained/models/fig2_Qwen3.5-2B-Base.png) | [png](figures/untrained/models/fig2_Qwen3.5-2B-Base.png) |

## Reproduction

`prenorm-untrained-pages` (all five pages; `--pages` for some). It reads the per-token arrays of the trained runs and of `configs/untrained.yaml`, reruns each page's analysis on both and draws each figure twice with that page's own code.
