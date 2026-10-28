# Does the norm curve depend on the prompt?: trained and untrained

The figures of [`prompts/`](../../prompts/README.md), drawn again by the same code for the 13 architectures that were also measured with random weights ([`untrained/`](../README.md) explains how they were built). Each pair shows **the trained checkpoints first, then the same architectures untrained**. The two figures of a pair share their axis ranges, so heights can be compared directly. The trained figures are those of `prompts/` without the 7 larger models that were not run untrained (Qwen2.5-3B, Qwen3-4B-Base, Qwen3.5-4B-Base, SmolLM3-3B-Base, Qwen2.5-7B, Qwen3.5-9B-Base, Mistral-7B-v0.3); `prompts/` explains every figure in more detail.

> ### What changes without training
>
> 1. **A prompt effect exists without training,** except in Qwen3.5. In the 11 architectures with softmax attention the per-prompt norm curves differ by 1.8–25.3 times the shuffled-prompt level untrained, against 1.8–5.6 trained. In Qwen3.5, whose blocks mostly use linear attention, the untrained effect is 0.9–1.0 (significant at 0–4% of the middle layers).
> 2. **The differences themselves are smaller untrained:** a typical prompt is 0.2–2.8% from the median prompt (shuffled 0.2–1.1%), against 1.7–3.5% trained (shuffled 1.1–1.9%).

## 1. The curves, prompt by prompt

**Trained:**

![prompt_curves, trained](figures/trained/prompt_curves.png)

**Untrained:**

![prompt_curves, untrained](figures/untrained/prompt_curves.png)

**How to read it.**

- The largest model of each family. Each thin line is one of the 64 texts: the median norm of its tokens (position 0 excluded) at every block input, log scale. Black: the median over the texts.

**What we see.**

- **In both, the thin lines overlap at this scale:** the prompts differ by a few percent (next figure), too little to see on a log axis. Untrained the curve bends down like a random walk; trained it has the fast end of `stat/`.

## 2. Zooming in on the differences

**Trained:**

![prompt_deviation, trained](figures/trained/prompt_deviation.png)

**Untrained:**

![prompt_deviation, untrained](figures/untrained/prompt_deviation.png)

**How to read it.**

- Thin lines: each prompt's median norm divided by the median over prompts at the same depth, in %. Thick blue: 5th and 95th percentiles of the 64 prompts. Grey band (dashed edges): the same range when the tokens are shuffled between prompts, keeping their positions: how much prompts differ by chance.

**What we see.**

- **Typical difference** (standard deviation of the log, median over the middle layers): 0.2–2.8% untrained, 1.7–3.5% trained; by chance 0.2–1.1% and 1.1–1.9%.
- **Real prompts differ beyond chance** (significant at half of the middle layers or more) in 11 of 13 architectures untrained and 13 of 13 trained.

## 3. The prompt effect, depth by depth

**Trained:**

![prompt_effect_by_depth, trained](figures/trained/prompt_effect_by_depth.png)

**Untrained:**

![prompt_effect_by_depth, untrained](figures/untrained/prompt_effect_by_depth.png)

**How to read it.**

- One line per model: the variance of the prompts' log median norm divided by its mean over 200 shuffles. 1 (dotted) = prompts differ only by chance. Open circles: not significant (permutation p > 0.05). Log scale.

**What we see.**

- **Untrained, softmax attention:** 1.8–25.3 (median over the middle layers), significant at 87–100% of them; above the trained value in 8 of 11 architectures.
- **Untrained Qwen3.5:** 0.9–1.0, at chance.
- **Trained:** 1.8–5.6, significant at 91–100% of the middle layers.
- **Why untrained prompts differ is not tested here.** One possibility: with random weights attention spreads its weight almost evenly over the context, so every token of a text receives a component shared by the whole text; Qwen3.5's linear-attention blocks would not.

## 4. Concentration inside and between prompts

**Trained:**

![prompt_concentration, trained](figures/trained/prompt_concentration.png)

**Untrained:**

![prompt_concentration, untrained](figures/untrained/prompt_concentration.png)

**How to read it.**

- Largest model of each family. Var/E² of the norms inside a prompt (green, median over the 64 prompts), between the prompts' mean norms (blue), between shuffled prompts (dotted) and for random Gaussian vectors of the same width, 1/(2d) (dash-dot). Log scale; dashed: without the huge tokens.

**What we see.**

- **Inside a prompt** (without huge tokens): 0.8–7.1 × 1/(2d) untrained, 9–64 × 1/(2d) trained (medians over the middle layers).
- **Between prompts:** 0.01–1.23 × 1/(2d) untrained, 0.33–4.12 × 1/(2d) trained.

## 5. The three phases, prompt by prompt

**Trained:**

![prompt_fit_parameters, trained](figures/trained/prompt_fit_parameters.png)

**Untrained:**

![prompt_fit_parameters, untrained](figures/untrained/prompt_fit_parameters.png)

**How to read it.**

- The three-phase fit of `stat/` on each prompt's median-norm curve (blue dots), on all prompts pooled (black tick) and on shuffled pseudo-prompts (grey bar: their 5–95% range). A: middle-phase growth; B: late-phase growth (% per block); C: start of the late phase τ2/L.

**What we see.**

- **Late-phase growth across prompts:** standard deviation 0.05–0.25 points untrained (shuffled 0.02–0.09), 0.26–2.56 trained (shuffled 0.17–1.77).
- **Untrained the phases are those of a smoothly slowing curve** ([`stat/` pairs](../stat/README.md), section 1), so these parameters describe the fit more than a mechanism.

## 6. Summary per model

**Trained:**

![prompt_summary, trained](figures/trained/prompt_summary.png)

**Untrained:**

![prompt_summary, untrained](figures/untrained/prompt_summary.png)

**How to read it.**

- One row per model; every value is the median over the middle layers. A: how much the norm curves differ (real and shuffled); B: the prompt effect for three summaries of a prompt's norm; C: whether the concentration inside a prompt depends on the prompt; D: the concentration levels and 1/(2d).

**What we see.**

- **A:** the typical difference between prompts is above its shuffled level in 12 of 13 rows untrained and 13 of 13 trained.
- **D:** the concentration inside a prompt is 0.8–7.1 × 1/(2d) untrained and 9–64 × 1/(2d) trained (section 4).

## Reproduction

`prenorm-untrained-pages` (all five pages; `--pages` for some). It reads the per-token arrays of the trained runs and of `configs/untrained.yaml`, reruns each page's analysis on both and draws each figure twice with that page's own code.
