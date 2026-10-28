# How different the tokens are: trained and untrained

The figures of [`spread/`](../../spread/README.md), drawn again by the same code for the 13 architectures that were also measured with random weights ([`untrained/`](../README.md) explains how they were built). Each pair shows **the trained checkpoints first, then the same architectures untrained**. The two figures of a pair share their axis ranges, so heights can be compared directly. The trained figures are those of `spread/` without the 7 larger models that were not run untrained (Qwen2.5-3B, Qwen3-4B-Base, Qwen3.5-4B-Base, SmolLM3-3B-Base, Qwen2.5-7B, Qwen3.5-9B-Base, Mistral-7B-v0.3); `spread/` explains every figure in more detail.

> ### What changes without training
>
> 1. **Untrained tokens have almost the same norm.** In the middle layers a typical token is ±1.8–5.0% from the typical norm untrained, ±7.9–15.0% trained; Var/E² is 1.3–7.3 times its value for random Gaussian vectors untrained, 10–69 times trained.
> 2. **What sets a token's norm changes with training.** Untrained, the token's identity explains 1–16% of the variance of log‖x‖ and its position in the text 2–72%. Trained, the identity explains 42–76% and the position 1–9%.

## 1. The variance of the norms

**Trained:**

![norm_variance_by_depth, trained](figures/trained/norm_variance_by_depth.png)

**Untrained:**

![norm_variance_by_depth, untrained](figures/untrained/norm_variance_by_depth.png)

**How to read it.**

- One panel per family. The variance of log‖x‖ over all tokens (position 0 excluded) at every block input, log scale; band: 95% bootstrap interval. Right axis: the same as a typical deviation from the typical norm.

**What we see.**

- **About ten times smaller untrained.** Median over the middle layers: 0.0003–0.0024 untrained (±1.8–5.0%), 0.0058–0.0194 trained (±7.9–15.0%).
- **At the output** (input of the final normalisation) the variance is above its middle-layer median in 2 of 13 architectures untrained and 13 of 13 trained.

## 2. The bulk and the tail

**Trained:**

![norm_bulk_and_tail, trained](figures/trained/norm_bulk_and_tail.png)

**Untrained:**

![norm_bulk_and_tail, untrained](figures/untrained/norm_bulk_and_tail.png)

**How to read it.**

- A: the ratio of the 90th to the 10th percentile of the token norms (1 = all equal). B: the largest norm divided by the median, log scale; dotted: 10×. One line per model, colour = family.

**What we see.**

- **Bulk:** a 90th/10th ratio of 1.05–1.12 untrained against 1.22–1.43 trained (medians over the middle layers).
- **Tail:** the largest token is 1.13–2.03 times the median untrained (position 0 excluded, largest over the middle layers), 1.5–91.7 times trained.

## 3. The variance of the updates

**Trained:**

![variance_other_quantities, trained](figures/trained/variance_other_quantities.png)

**Untrained:**

![variance_other_quantities, untrained](figures/untrained/variance_other_quantities.png)

**How to read it.**

- For every block, the variance across tokens of the log of A: the update size ‖Δx‖; B: the angle turned; C: the relative step ‖Δx‖/‖x‖. Log scale, one line per model.

**What we see.**

- **Every block treats the tokens much more alike untrained:** the variance of log‖Δx‖ is 0.0004–0.0043 untrained and 0.022–0.048 trained (medians over blocks); for the angle 0.0005–0.0037 and 0.021–0.050.

## 4. What makes a token's norm larger or smaller?

**Trained:**

![variance_sources, trained](figures/trained/variance_sources.png)

**Untrained:**

![variance_sources, untrained](figures/untrained/variance_sources.png)

**How to read it.**

- The share of the variance of log‖x‖ explained by grouping the tokens A: by token id, B: by position in the text, C: by text. The three groupings overlap, so the shares do not add up.

**What we see.**

- **Token identity:** 1–16% untrained, 42–76% trained (medians over the middle layers).
- **Position:** 2–72% untrained, 1–9% trained. **Text:** 0–53% and 1–6%. With random weights the small differences between tokens come mostly from where they sit and which text they are in; training makes the token itself the main source.

## 5. Concentration: the variance relative to the size

**Trained:**

![norm_concentration_by_depth, trained](figures/trained/norm_concentration_by_depth.png)

**Untrained:**

![norm_concentration_by_depth, untrained](figures/untrained/norm_concentration_by_depth.png)

**How to read it.**

- One panel per family: Var/E² of ‖x‖ across tokens at every depth (log scale; dashed: without the huge tokens). Right axis: the same as standard deviation / mean. For random vectors with d independent Gaussian coordinates, Var/E² ≈ 1/(2d).

**What we see.**

- **Close to random vectors untrained:** 1.3–7.3 × 1/(2d) over the middle layers, against 10–69 × 1/(2d) trained.

## Reproduction

`prenorm-untrained-pages` (all five pages; `--pages` for some). It reads the per-token arrays of the trained runs and of `configs/untrained.yaml`, reruns each page's analysis on both and draws each figure twice with that page's own code.
