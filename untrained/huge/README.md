# The huge tokens: trained and untrained

The figures of [`huge/`](../../huge/README.md), drawn again by the same code for the 13 architectures that were also measured with random weights ([`untrained/`](../README.md) explains how they were built). Each pair shows **the trained checkpoints first, then the same architectures untrained**. The two figures of a pair share their axis ranges, so heights can be compared directly. The trained figures are those of `huge/` without the 7 larger models that were not run untrained (Qwen2.5-3B, Qwen3-4B-Base, Qwen3.5-4B-Base, SmolLM3-3B-Base, Qwen2.5-7B, Qwen3.5-9B-Base, Mistral-7B-v0.3); `huge/` explains every figure in more detail.

The other figures of `huge/` (which sublayer makes the huge tokens, which tokens become huge, whether their size is the same in every text, other kinds of text) describe the huge tokens themselves, so they have no untrained counterpart.

> ### What changes without training
>
> 1. **No huge token without training.** No token of the untrained networks exceeds 10× the median norm at any middle layer; trained, 11 of 13 architectures have huge tokens (64–250 in the 64 texts).
> 2. **The first token is only slightly larger untrained:** its largest ratio to the median norm over the middle layers is 1.06–2.20 (median over texts), against 4–493 trained.

## 1. Census: which tokens are huge

**Trained:**

![huge_census, trained](figures/trained/huge_census.png)

**Untrained:**

![huge_census, untrained](figures/untrained/huge_census.png)

**How to read it.**

- One row per model; every point is a token of the 64 WikiText texts. x: the largest ratio of its norm to the median norm of the other tokens over the middle layers (log scale). Huge: above 10×; persistent: above it at ≥ 50% of the middle layers. Right: the number of huge tokens of each kind.

**What we see.**

- **Untrained: every row reads 'none'.** The largest ratio of any token is 1.13–2.03 (later tokens) and 1.06–2.20 (first token, median over texts).
- **Trained:** a persistent huge first token in all 64 texts for 11 of 13 architectures, and transient later huge tokens in 3 of 13.

## 2. Through depth

**Trained:**

![huge_depth, trained](figures/trained/huge_depth.png)

**Untrained:**

![huge_depth, untrained](figures/untrained/huge_depth.png)

**How to read it.**

- One panel per family: the norm of the persistent huge token divided by the median norm of the other tokens, at every sublayer input (median over the 64 texts, log scale). For models without one, the first token. Dashed: 10×.

**What we see.**

- **Untrained: at most a short bump at the start.** The first token's peak is 1.1–6.0 times the median, at relative depth 0.01–0.15; over the middle layers it stays below 2.2× (median over texts).
- **Trained:** a persistent huge token is, by definition, above 10× for at least half of the middle layers.

## 3. Absolute norms

**Trained:**

![huge_absolute, trained](figures/trained/huge_absolute.png)

**Untrained:**

![huge_absolute, untrained](figures/untrained/huge_absolute.png)

**How to read it.**

- Solid: the norm of the persistent huge token; dashed: the median norm of the tokens at positions ≥ 1; same colour = same model; every sublayer input, log scale.

**What we see.**

- **Untrained only the dashed lines remain** (panel titles: no huge token).
- **Trained,** in the 11 of 13 architectures with a persistent huge token, the solid line sits far above the dashed one over the middle layers.

## Reproduction

`prenorm-untrained-pages` (all five pages; `--pages` for some). It reads the per-token arrays of the trained runs and of `configs/untrained.yaml`, reruns each page's analysis on both and draws each figure twice with that page's own code.
