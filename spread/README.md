# How different are the tokens? The variance of the norms through depth

The other pages follow the **median** token: its norm ([stat/](../stat/README.md)), its updates and its direction. This page looks at the **spread around it**: at each depth, how different the norms of the tokens are, what the extreme tokens are, and what makes a token larger or smaller than the others. It covers all 20 models, on the per-token arrays of the 64 WikiText texts already measured (no model is re-run). The first token of each text (position 0, the attention sink) is left out, as elsewhere.

**Why the variance of the logarithm.** Norms grow by factors of 10 to 1000 through depth, so the variance of ‖x‖ itself would mostly follow the growth of the median. The variance of log‖x‖ measures *relative* differences and does not depend on the scale. Its square root σ reads as a percentage: a typical token is about e^σ − 1 above or below the typical norm. For example, a variance of 0.01 is ±11% and 0.1 is ±37%.

> ### Main findings
>
> 1. **Tokens have similar norms at every depth.** In the middle of the network the variance of log‖x‖ is 0.006–0.098 (median over layers), a typical deviation of ±8% to ±37%. All tokens grow together; the spread does not grow with the norm.
> 2. **The last block widens the spread** in 18 of 20 models: the variance at the output is 0.022–0.238.
> 3. **A few huge tokens, in 7 of 20 models.** They are up to 808× the median norm and at most 1.6% of the tokens, but they can dominate the variance. Most are very common, low-meaning tokens (most frequent: `␣the`, `␣`, `1`, `▁`, `in`); in Qwen2.5-7B they are the second token of a text. This matches the "massive activations" described in the literature.
> 4. **A token's norm is mostly set by which token it is.**
>    - **At the embedding** this is exact in every model except GPT-2 (100% of the variance; 70–96% in GPT-2, whose embedding adds a position vector).
>    - **In the middle layers** the token's identity still explains 27–76% in 19 models (median over layers), against 1–21% for its position and 0–7% for the text. The exception is Mistral 7.2B, where the huge tokens dominate the variance and identity explains almost none of it.
> 5. **Relative to their size, the norms are concentrated, but much less than random vectors.** Without the huge tokens, Var/E² (variance / squared mean) is 0.006–0.022 in the middle layers, a standard deviation of 8–15% of the mean. That is 10–106 times the value for random vectors of the same width. The huge tokens raise it up to 124 (Mistral 7.2B).

## 1. The variance of the norms

![variance](figures/norm_variance_by_depth.png)

**How to read it.**

- **Panels and lines.** One panel per family and one line per model.
- **Left axis:** the variance of log‖x‖ over all tokens at that depth, on a log scale. The band is a 95% interval from resampling whole texts.
- **Right axis:** the same as a typical deviation: ±10% means a typical token's norm is 10% above or below the typical norm.
- **The x-axis** is the depth: 0 is the embedding, 1 the input of the final normalisation.

**What we see.**

- **At the embedding:** a variance of 0.006–0.060 (±8% to ±28%).
- **Through the network the spread stays of the same order** (variance mostly 0.005–0.1), while the median norm grows by a factor 10 to 1000 ([stat/](../stat/README.md)). The norms of most tokens grow at nearly the same rate.
- **GPT-2 1.6B: the bulk widens in the last third** (90/10 ratio up to 3.9, section 2). Here the tokens really do drift apart, not just a few of them.
- **Spikes are huge tokens** (section 2). They appear in the families where some layers have a few tokens with a very large norm.
- **The last block widens the spread** in 18 of 20 models.

## 2. The bulk and the tail

![bulk and tail](figures/norm_bulk_and_tail.png)

**How to read it.**

- **A, the bulk:** the norm of the 90th-percentile token divided by that of the 10th-percentile token. 1.3 means the larger ordinary tokens are 30% longer than the smaller ones.
- **B, the tail:** the largest norm at that depth divided by the median, on a log scale. The dotted line is 10×.

**What we see.**

- **The bulk is narrow.** The 90/10 ratio is 1.22–1.43 in the middle layers (median over layers). The exception is GPT-2 1.6B, whose bulk widens in its last third.
- **The tail is a separate phenomenon.** In 7 models a few tokens exceed 10× the median in the middle layers, while the bulk stays narrow:

| Model | tokens above 10× the median | largest / median | layers | median position | most common tokens |
|---|---:|---:|---|---:|---|
| SmolLM2 135M | 48 (0.42%) | 12× | 3–5 of 30 | 7 | `␣the` (29), `␣` (19) |
| SmolLM2 362M | 31 (0.27%) | 18× | 4–11 of 32 | 68 | `␣the` (16), `␣` (15) |
| SmolLM2 1.7B | 186 (1.63%) | 92× | 2–7 of 24 | 22 | `␣the` (144), `␣` (21), `␣of` (3), `␣'` (2) |
| Qwen2.5 3.1B | 55 (0.49%) | 115× | 3–34 of 36 | 43 | `1` (18), `2` (9), `␣` (3), `␣number` (3) |
| Qwen2.5 7.6B | 12 (0.11%) | 450× | 4–26 of 28 | 1 | `␣ships` (1), `␣United` (1), `␣U` (1), `␣transfer` (1) |
| Qwen3 4B | 4 (0.04%) | 140× | 17–34 of 36 | 166 | `␣` (2), `␣soon` (1), `2` (1) |
| Mistral 7.2B | 64 (0.52%) | 808× | 1–30 of 32 | 6 | `▁` (13), `in` (12), `of` (11), `on` (7) |

- **Which tokens.** They are mostly frequent tokens with little meaning of their own, such as articles, prepositions, digits and spaces. Models are known to give a few such tokens "massive activations", which act as anchors for attention, like the first token (Sun et al., 2024, *Massive Activations in Large Language Models*).
- **Where they live.** They appear inside the network, from block 1 at the earliest (the layers column gives the range for each model). At the output, the largest token is only 2.1–2.8× the median: the huge tokens are gone before the final normalisation.
- **Qwen2.5-7B** is special: its huge tokens are the second token of a text (median position 1), whatever the word. Probably the second token takes over part of the role of the first one.

## 3. The variance of the updates

![other](figures/variance_other_quantities.png)

**How to read it.** For every block, the variance across tokens of the logarithm of A: the size of the update; B: the angle the token turns; C: the update relative to the token's length. One line per model, colour = family. Log scales.

**What we see.**

- **Updates usually vary more between tokens than norms do.** The update size varies more than the norm in 18 of 20 models, by a factor 0.2–4.2 (median variance over blocks, update size divided by norm).
- **The other two quantities.** The angle turned has a median variance of 0.02–0.16, and the relative step 0.02–0.16. They are highest in the first blocks and, for Mistral and SmolLM2, through much of the network.
- **Varying updates, similar norms.** A block can change one token a lot and another little, yet the norm, which accumulates all the updates, stays similar across tokens.

## 4. What makes a token's norm larger or smaller?

![sources](figures/variance_sources.png)

**How to read it.**

- **Each panel groups the tokens in one way,** and gives the share of the variance of log‖x‖ that the grouping explains:
  - **A, which token it is:** all occurrences of the same token;
  - **B, where it is in the text:** position bins;
  - **C, which text it is in.**
- **Values.** 100% means the grouping explains all the differences; 0 means it explains none.
- **The shares overlap,** so they do not add up.

**What we see.**

- **At the embedding the token decides everything**, except in GPT-2, whose position vectors explain the rest (3–24% by position at depth 0).
- **Identity remains the main factor in the middle layers:** -1 to 76% (median over layers). At the output it is 23–53%. The rest comes from the context, which changes the same token's norm from one sentence to another.
- **Position and text explain little:** 1–21% and 0–7%.
- **Exception.** In models with huge tokens, the identity share drops in the layers where they appear. The same word is huge in some sentences and ordinary in others, so its identity cannot explain the variance they add.

## 5. Concentration: the variance relative to the size

![concentration](figures/norm_concentration_by_depth.png)

**How to read it.**

- **The y-axis is Var/E²:** the variance of ‖x‖ across tokens divided by the square of its mean, i.e. (standard deviation / mean)². The right axis gives standard deviation / mean. Log scale.
- **Why divide by E² and not E.** Var/E keeps the unit of the norm and would grow with it through depth. Var/E² does not change when all norms are multiplied by the same factor, so it measures concentration relative to the size. By Chebyshev's inequality, a fraction at most Var/(E²ε²) of the tokens stray more than ε·E from the mean.
- **Solid lines:** all tokens, with a 95% band from resampling texts.
- **Dashed lines:** without the huge tokens (above 10× the median at that depth), for the 7 models that have some.
- **Reference.** For random vectors with d independent Gaussian coordinates, Var/E² ≈ 1/(2d): 1.2e-04 to 8.7e-04 for these widths (d is in the legend).

**What we see.**

- **Without the huge tokens, the norms are concentrated around their mean:** Var/E² = 0.006–0.022 in the middle layers, a standard deviation of 8–15% of the mean.
- **Much less concentrated than random vectors:** 10–106 times 1/(2d). Section 4 shows that a large part of the differences comes from which token it is.
- **Same answer as the variance of log‖x‖** (section 1) in the 13 models without huge tokens: their ratio is 0.94–1.11. For small spreads both measure (standard deviation / mean)².
- **Along depth** (Var/E² without the huge tokens, last quarter of the layers vs first quarter):
  - **lower**, i.e. more concentrated, in 14 of 20 models;
  - **higher** in GPT-2 1.6B, SmolLM3 3.1B, Qwen2.5 3.1B, Mistral 7.2B;
  - **within 10%** in Qwen3.5 1.9B, Qwen3.5 4.2B.
- **The huge tokens destroy the concentration.** Including them multiplies Var/E² by up to 7,225 (Mistral 7.2B), 3,864 (Qwen2.5 7.6B), 394 (SmolLM2 1.7B), 377 (Qwen3 4B), 127 (Qwen2.5 3.1B), 7 (SmolLM2 362M).
  - **Mistral 7.2B** reaches Var/E² = 124 at layer 2 (a standard deviation of 1,112% of the mean). There, 64 of 12,224 tokens carry 81% of the sum of the norms.

## Caveats

- **WikiText only.** These statistics are measured on 64 WikiText texts; position 0 is excluded throughout.
- **Variances are sensitive to the tail.** Section 2 separates the bulk from the tail for this reason.
- **ω² is an estimate.** It corrects for the number of groups but can be slightly negative when a grouping explains nothing.

## Data and reproduction

- `summary.csv` has one row per model; `curves.csv` has every plotted value for every model and layer.
- **To reproduce:** run `prenorm-spread`. It reads the saved per-token arrays only, takes about a minute and uses little memory.
