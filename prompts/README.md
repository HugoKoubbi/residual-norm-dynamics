# Does the norm curve depend on the prompt?

[stat/](../stat/README.md) pools the tokens of 64 texts into one median-norm curve per model. Here each text is treated as a **prompt** of its own. We compute its curve exactly as in stat/ (at every block input, the median norm of the prompt's tokens) and ask whether the curves of different prompts really differ. We also measure how **concentrated** the norms are, relative to their size, inside a prompt and between prompts.

**The prompts.** The 64 WikiText excerpts are drawn at random from different articles, which approximates i.i.d. prompts. They have 48 to 511 tokens (median 151).

**Chance alone makes prompts differ.** Each prompt has only a few hundred tokens, so its median would wobble even if the prompt had no effect. Every comparison is therefore made against **shuffled prompts**: the tokens are reassigned at random between prompts, each prompt keeping exactly the same positions (position matters, and prompts differ in length). This is repeated 200 times. Real prompts that differ more than shuffled ones differ because of their content.

**Concentration** is measured by **Var/E²**, the variance of the norms divided by the square of their mean, i.e. (standard deviation / mean)². It does not change when all norms are multiplied by the same factor, so it can be compared across depths although the norm grows 10–2,000× (Var/E would grow with the norm). By Chebyshev's inequality it bounds how far a norm strays from the mean: P(|‖x‖/E − 1| > ε) ≤ Var/(E²ε²).

**Middle layers** below means every block input except the embedding output and the last one. **Huge tokens** are tokens whose norm exceeds 10× the median at that depth (the massive activations of [spread/](../spread/README.md)); 7 of the 20 models have some.

> ### Main findings
>
> 1. **The prompt matters, but little.** In the middle layers, a prompt's median norm typically differs from the median prompt by 1.8–3.9%, against 1.1–2.0% for shuffled prompts.
>    - **Beyond chance:** the variance between real prompts is 1.8–6.2 times the chance level (median over the middle layers).
>    - **Significant at most depths:** p ≤ 0.05 at 91–100% of the middle layers, depending on the model.
> 2. **The effect is strongest near the output.** In 17 of 20 models, the ratio to chance is more than 1.5 times larger in the last third of the layers than before.
> 3. **The type of text matters at least as much as the individual prompt.** The curves of the six kinds of text of [corpora/](../corpora/README.md) differ by 2.1–5.1%. This is more than the WikiText prompts differ among themselves in 13 of 20 models.
> 4. **The three phases of stat/ hold prompt by prompt.** Fitted to each prompt separately:
>    - **The start of the late phase** (τ2) is within one layer of the pooled value for 66–100% of prompts. Across models, the pooled τ2/L ranges over 0.50–0.90; within a model, the prompts spread over at most 0.12 (10th to 90th percentile).
>    - **The late growth rate** varies by 1–20% between prompts (standard deviation / pooled value). That is more than between shuffled prompts in 17 of 20 models.
>
>    The phase structure is a property of the model; the prompt only nudges it.
> 5. **Concentration (Var/E²), without the huge tokens:**
>    - **Inside a prompt:** Var/E² = 0.005–0.020, a standard deviation of 7–14% of the mean. That is 9–91 times the value for random vectors of the same width: token norms are much less concentrated than random vectors' norms.
>    - **Between prompts:** the prompts' mean norms are 7–36 times more concentrated (Var/E² = 2.1e-04–1.4e-03), but still 2.3–7.1 times less concentrated than chance alone would make them.
>    - **The concentration inside a prompt depends on the prompt:** the variance of log(Var/E²) between prompts is 1.7–3.9 times the chance level.
> 6. **The huge tokens break the concentration.** One huge token dominates the mean and the variance of its prompt. In the 7 models that have them, including them multiplies Var/E² between prompts by up to 130 (Qwen2.5 7.6B).

## 1. The curves, prompt by prompt

![curves](figures/prompt_curves.png)

**How to read it.**

- **Panels.** One panel per family, showing its largest model.
- **Thin lines.** Each is one prompt: the median norm of its tokens at every depth, exactly the statistic of stat/ restricted to that prompt.
- **Black line.** The median over prompts. Log scale.

**What we see.**

- **The curves of all prompts are nearly on top of each other.** Between the embedding and the last layer, the median norm grows by a factor of 10–2,362 depending on the model. At that scale, the prompt hardly matters.
- **Every prompt follows the shape of the pooled curve.** The differences are only visible when zoomed in (next figure).

## 2. Zooming in on the differences

![deviation](figures/prompt_deviation.png)

**How to read it.**

- **What is plotted.** Each prompt's curve is divided by the median prompt's curve at the same depth, in %. 0 = like the median prompt.
- **Thin blue lines:** the 64 real prompts. **Thick blue lines:** their 5th and 95th percentiles.
- **Grey band (dashed edges):** the same 5–95% range for shuffled prompts, i.e. what chance alone gives.
- **Interpretation.** Thick blue lines outside the grey band mean the real prompts differ more than chance.

**What we see.**

- **The real range is wider than the shuffled one** at every depth, in all 20 models (not only the six shown).
- **The real spread is a few percent:** 1.8–3.9% typical difference in the middle layers.
- **Individual prompts can be further away:** the thin lines reach 10–20% in some layers.

## 3. The prompt effect, depth by depth

![effect](figures/prompt_effect_by_depth.png)

**How to read it.**

- **The y-axis** is the variance between real prompts divided by the variance between shuffled prompts.
  - **1** (dotted line) means the prompt changes nothing.
  - **4** means the real differences are twice as large as chance (in standard deviation).
- **Open circles** are depths where the difference is not significant (p > 0.05).
- **One line per model,** one panel per family. Log scale.

**What we see.**

- **Above 1 everywhere:** at every middle layer in 20 of 20 models. The median ratio over the middle layers is 1.8–6.2.
- **The ratio rises in the last part of the network.** In 17 of 20 models it is more than 1.5 times larger in the last third than before. The late layers, which prepare the prediction, depend more on what the prompt says.

## 4. How concentrated are the norms? Variance relative to the size

![concentration](figures/prompt_concentration.png)

**How to read it.**

- **The y-axis is Var/E²** = (standard deviation / mean)². The right axis gives the same as standard deviation / mean: 0.01 means the norms typically differ from their mean by 10%. Log scale.
- **Green: inside a prompt.** Var/E² over the prompt's tokens, median over the 64 prompts.
- **Blue: between prompts.** Var/E² over the 64 prompts' mean norms.
- **Grey dotted: chance.** The blue quantity for shuffled prompts.
- **Orange dash-dot: random vectors.** A vector of d independent Gaussian coordinates has Var/E² ≈ 1/(2d) for its norm. This is the textbook concentration of measure: the reference for the norms of random vectors.
- **Solid: all tokens. Dashed: without the huge tokens.** They coincide in models without huge tokens.
- **Panels.** The largest model of each family; all 20 models are in figure 6, panel D.

**What we see.**

- **Inside a prompt, the norms vary by about a tenth of their size.** Without the huge tokens, Var/E² = 0.005–0.020 in the middle layers (standard deviation 7–14% of the mean).
  - **Far above random vectors:** 9–91 times 1/(2d). [spread/](../spread/README.md) shows that a large part of the differences comes from which token it is.
- **Between prompts, the mean norms are 7–36 times more concentrated.** Var/E² = 2.1e-04–1.4e-03, i.e. a standard deviation of 1.5–3.8% of the mean. Averaging a few hundred tokens makes the mean norm of a prompt stable.
  - **Still above chance:** 2.3–7.1 times the shuffled level (blue above dotted grey).
- **Along depth** (inside a prompt, without the huge tokens, last quarter of the layers vs first quarter):
  - **lower**, i.e. more concentrated, in 16 of 20 models;
  - **higher** in GPT-2 1.6B, SmolLM3 3.1B, Mistral 7.2B;
  - **within 10%** in Qwen3.5 1.9B.
- **With the huge tokens (solid lines), concentration breaks down** in the 7 models that have them:
  - **Between prompts:** Var/E² is up to 130 times larger (Qwen2.5 7.6B), because it then mostly counts which prompts contain a huge token.
  - **Inside a prompt:** the median prompt's Var/E² at least doubles wherever most prompts contain a huge token:
    - **SmolLM2 135M:** at 3% of the middle layers, up to Var/E² = 0.67 (a standard deviation of 82% of the mean);
    - **SmolLM2 362M:** at 26% of the middle layers, up to Var/E² = 0.31 (a standard deviation of 55% of the mean);
    - **SmolLM2 1.7B:** at 26% of the middle layers, up to Var/E² = 15 (a standard deviation of 392% of the mean);
    - **Qwen2.5 3.1B:** at 9% of the middle layers, up to Var/E² = 0.95 (a standard deviation of 98% of the mean);
    - **Mistral 7.2B:** at 97% of the middle layers, up to Var/E² = 113 (a standard deviation of 1,062% of the mean);

## 5. The three phases, prompt by prompt

![fits](figures/prompt_fit_parameters.png)

**How to read it.**

- **The fit.** The three-phase fit of stat/ is applied to every prompt's curve. It finds a growth rate in each phase and the two phase boundaries.
- **One row per model:**
  - **blue dots:** the 64 prompts;
  - **black tick:** the fit of the pooled curve (the stat/ result);
  - **grey bar under the row:** the 5–95% range of shuffled pseudo-prompts.
- **Panels.** A: growth per block in the middle phase. B: growth per block in the late phase. C: where the late phase starts.

**What we see.**

- **C: the late phase starts at the same layer for almost every prompt.**
  - **Within one layer:** 66–100% of prompts land within one layer of the pooled τ2.
  - **Moves of one layer are partly chance.** In the 11 models where τ2 moves for more than 10% of real prompts (19–77% of them), it also moves for 5–59% of shuffled pseudo-prompts. The fit then hesitates between two neighbouring layers.
  - **Exceptions:** more than 5% of prompts are further away in GPT-2 774M (25%), GPT-2 1.6B (34%), SmolLM3 3.1B (6%), Qwen3.5 752M (9%).
- **A, B: growth rates vary a little.** The late rate varies by 1–20% (relative standard deviation). The dots spread more than the grey bar in 17 of 20 models.
- **The differences between models are much larger** than those between prompts of the same model.

## 6. Summary per model

![summary](figures/prompt_summary.png)

**How to read it.** Every value is a median over the middle layers.

- **A.** The typical difference of the curves, in %:
  - **blue:** between real prompts;
  - **grey:** between shuffled prompts (chance);
  - **orange:** between the six kinds of text.
- **B.** The prompt effect of figure 3, with three summaries of a prompt's tokens:
  - their median norm (as in stat/);
  - their mean norm without the huge tokens;
  - their mean norm with all tokens.
- **C.** Whether the concentration inside a prompt (its Var/E²) depends on the prompt: the variance of log(Var/E²) across real prompts over that across shuffled prompts.
- **D.** The concentration levels of figure 4, for all 20 models, with 1/(2d) for random vectors (orange tick).

**What we see.**

- **A: blue is to the right of grey in 20 of 20 models.** Prompts differ beyond chance, by 0.4–2.5 percentage points more.
- **A: orange is to the right of blue in 13 of 20 models.** In these models, changing the kind of text (code, stories, French, shuffled words...) moves the curve more than changing the WikiText excerpt.
- **B: the median and the mean without huge tokens give similar ratios** (1.8–6.2 and 2.3–7.1).
- **B: the mean with all tokens fails in models with huge tokens** (0.2–3.4 in these 7 models). It then measures how many huge tokens a prompt contains rather than its typical norm.
  - **Mistral 7.2B** has the lowest ratio (0.21). Every real prompt contains exactly one huge token. Shuffling gives some prompts none and others several (variance of the count across prompts: 0.0 real, 0.9 shuffled), so real prompts look more alike than chance. The ratio is below 1 in Qwen2.5 7.6B, Mistral 7.2B.
  - **This is why stat/ and this page use the median.**
- **C: the concentration inside a prompt depends on the prompt** (1.7–3.9 times chance without the huge tokens). Some prompts have more varied tokens than others. With all tokens the ratio falls to 0.01–1.09 in Qwen2.5 3.1B, Qwen2.5 7.6B, Qwen3 4B, Mistral 7.2B, where the huge tokens dominate Var/E².
- **D: inside a prompt (green) is the least concentrated level in every model.** Green is 9–91 times the random-vector value (orange) and 7–36 times the between-prompt level (blue).

## Caveats

- **The 64 WikiText prompts are approximately i.i.d.** They come from different articles but share a style (encyclopedic English).
- **Prompt lengths vary** from 48 to 511 tokens. The shuffle keeps each prompt's exact positions, so length and position effects are part of the chance level, not of the prompt effect.
- **The p-values come from permutations:** 200 shuffles, so the smallest possible p is 0.005. The fit parameters of shuffled prompts use 20 shuffles (20 × 64 pseudo-prompts).
- **The huge-token threshold (10× the median) is a convention,** the same as in spread/.

## Data and reproduction

- `summary.csv` has one row per model; `curves.csv` has the depth-by-depth values. Both also give Var/E (the variance divided by the mean, in units of the norm) next to Var/E².
- **To reproduce:** run `prenorm-prompts`. It reads the saved per-token arrays only, runs no model and takes about a minute.
