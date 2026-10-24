# The shape of the next-token distribution through depth: rank profiles and their power law

**The idea.** Take the logits of the next-token distribution, sort them by size and plot them against their rank in log-log; fit a straight line. Then do it at every depth, by reading each intermediate vector through the model's output embedding, and follow the fitted parameters along the depth. Done here for 13 models on the same 64 WikiText texts and 8 positions per text as [certainty/](../certainty/README.md).

**One adjustment: logits become log-probabilities.** Logits are defined only up to an additive constant: adding the same number to every logit changes nothing in the softmax, and their sign is arbitrary, so the log of a logit has no meaning. Subtracting the constant that makes them a distribution (their logsumexp) gives log p. So the plot of the sorted logits against log(rank) *is* the log-log plot of the sorted probabilities, and a straight line there is a power law:

> p_(r) ≈ e^a · r^(−s)  ⟺  log p_(r) = (sorted logit at rank r) − logsumexp ≈ a − s · log r

- **s, the slope:** a Zipf exponent. A large s means the probability falls quickly with rank (a peaked distribution); s = 1 is the classical Zipf law.
- **a, the intercept:** the fitted log-probability of the top-ranked token.
- **R²:** how straight the line is.
- **Fit range:** ranks 1 to 1000 for each sampled position; curves are means over positions.

**Two ways of reading an intermediate vector x:**

- **lens:** W_U · final_norm(x). This is the logit lens of [certainty/](../certainty/README.md); at the last layer it is exactly the model's output.
- **direct:** W_U · x, the output embedding applied to the raw vector, without the final norm, so that the length of x matters.

**Models.** The 13 models with at most 2B parameters were run (12 minutes in total; the largest needs about 8 GB of memory). The 7 larger ones (Qwen2.5-3B, Qwen3-4B-Base, Qwen3.5-4B-Base, SmolLM3-3B-Base, Qwen2.5-7B, Qwen3.5-9B-Base, Mistral-7B-v0.3) were not, to keep the computer usable; `prenorm-logit-ranks --all-local` measures them.

> ### Main findings
>
> 1. **At every depth, the sorted distribution is close to a power law.** Over ranks 1–1000 the median R² is 0.974–0.990 per model; even the worst layer of any model has R² ≥ 0.90.
> 2. **The output exponent is nearly the same in every model:** s = 1.31–1.68 (median 1.56), although vocabularies range from 49,152 to 248,320 tokens. The fitted top probability is 0.15–0.21.
> 3. **Along depth the exponent is not monotone.**
>    - **It peaks near the end.** It is largest in the last fifth of the network in 11 of 13 models (peak 1.30–2.46); the exceptions are SmolLM2 135M, SmolLM2 1.7B, which peak mid-depth.
>    - **The last block flattens it** in 9 of 13 models.
>
>    This is the same "sharpen, then hedge" pattern as in [certainty/](../certainty/README.md).
> 4. **Without the final norm, the exponent follows the norm of the vector.** Read directly by the output embedding, s grows with the RMS norm of x across depth: the log-log slope is 0.95–2.00 (median 1.19). A pure change of length would give exactly 1, because scaling x by c divides the softmax temperature by c. Values above 1 mean the direction also becomes more peaked.

## 1. The rank profiles

![profiles](figures/rank_profiles.png)

**How to read it.**

- **One panel per family,** showing its largest measured model.
- **The x-axis** is the rank of a token in the distribution (1 = most likely); **the y-axis** is its probability. Both are logarithmic.
- **Each curve is one depth,** from light (input) to dark (output). It is the geometric mean over the positions, i.e. the mean of log p at each rank.
- **The dashed lines** are the fitted power laws over ranks 1–1000 (shaded band).

**What we see.**

- **Straight lines over three to four decades of ranks.** The fits over ranks 1–1000 are very good.
- **The far tail bends down,** beyond about 10⁴ ranks: the least likely tokens are much less likely than the power law says.
- **Layer 0 is almost a vertical drop.** In these models the output embedding is the transposed input embedding, so the lens at layer 0 puts nearly all the probability on the current token (copying). The fitted exponent there is 5–16, an artefact; the figures below start at block 1.

### The first layers

![early](figures/rank_profiles_early_layers.png)

**How to read it.** The same profiles at layer 0, the token embedding itself (red), and after 1, 2, 4 and 8 blocks (light to dark blue), with the output (dotted). The legend gives the fitted exponent s of each curve.

**What we see.**

- **Layer 0 (the embedding) is not a power law.** Read through the output embedding, the token's own embedding gives its top-ranked token a probability of 0.92–1.00 on average, and all other tokens almost nothing: the curve drops vertically after rank 1. In these models the output embedding is the transposed input embedding, so the top token is usually the current token itself (copying): at 66–100% of the positions, the lowest in GPT-2 124M and 355M, whose embedding also contains a position vector, and in SmolLM2 135M (see the copying curves of [certainty/](../certainty/README.md)). The fitted exponent (5–16) only measures that drop.
- **One block is enough to make it a power law.** The exponent after layers 1, 2, 4, 8 is, in median over the 13 models, 1.28, 1.22, 1.17, 1.24; the output median is 1.56.
- **Almost no change over the first 8 layers** (within 0.2) in 7 of 13 models: the shape of the distribution is set by the first block, and later layers mostly move it in the last third of the network (section 2).
- **Flatter by layer 8:** GPT-2 774M, Qwen3.5 752M, Qwen3.5 1.9B.
- **Steeper by layer 8:** GPT-2 124M, GPT-2 355M, SmolLM2 135M. For GPT-2 124M (12 layers), layer 8 is already 67% of the depth.

## 2. The slope through depth

![exponent](figures/exponent_by_depth.png)

**How to read it.** The exponent s for each model (one panel per family), against the depth. The band is a 95% interval from resampling whole texts. Above the dotted line (s = 1) the distribution falls faster than the classical Zipf law.

**What we see.**

- **GPT-2** starts low after the first block (0.90–1.48). It rises to a maximum at 83–88% of the depth (1.86–2.34), and falls again in the last layers.
- **Qwen2.5 and Qwen3** stay near 1.1–1.4 through the middle, then rise in the last third, peaking at 86–96% of the depth.
- **Qwen3.5** goes *below* 1 in the middle (minimum 0.66–0.78, the flattest distributions of all), then rises steadily to the output.
- **The exceptions peak mid-depth:** SmolLM2 135M, SmolLM2 1.7B (largest at 42–57% of the depth, s up to 5.0). Their lens is already very concentrated in the middle layers (see the confidence curves of [certainty/](../certainty/README.md)).
- **The output values converge.** The exponents end at 1.31–1.68. The last block lowers s in 9 of 13 models (GPT-2 124M, GPT-2 355M, GPT-2 774M, GPT-2 1.6B, SmolLM2 135M, SmolLM2 362M, Qwen2.5 1.5B, Qwen3 596M, Qwen3 1.7B).

## 3. The intercept through depth

![intercept](figures/intercept_by_depth.png)

**How to read it.** e^a, the probability the fitted line gives to the most likely token (log scale). With the slope it fixes the whole line.

**What we see.**

- **The intercept follows the slope.** For a normalised distribution, a steeper line must start higher.
- **At the output, a is similar across models.** The fitted top probability is 0.15–0.21 in every model.

## 4. How good is the straight line?

![r2](figures/fit_quality_by_depth.png)

![windows](figures/exponent_windows.png)

**How to read them.**

- **First figure:** the R² of the log-log fit at every depth.
- **Second figure:** the output exponent fitted on three ranges of ranks: 1–100, 1–1000 and 100–10,000.

**What we see.**

- **The power law holds at every depth.** The lowest R² of any layer is 0.90–0.97 depending on the model, and the median over layers is 0.974–0.990.
- **The exponent depends only a little on the range of ranks.** At the output, the head (ranks 1–100) and the body (ranks 100–10,000) give exponents that differ by at most 0.21, i.e. at most 16% of the exponent. A single power law is a good first description over about four decades of ranks.

## 5. Without the final normalisation

![direct](figures/direct_exponent_vs_norm.png)

**How to read it.**

- **Same fit, without the final norm.** The fit is applied to W_U · x, the output embedding on the raw vector.
- **A:** the exponent against the depth, on a log scale.
- **B:** its growth since block 1 against the growth of the vector's norm (log-log). The dotted line is proportionality.
- **C:** the slope of B for each model.

**What we see.**

- **A huge range.** From block 1 to block L−1, the exponent grows by a factor 5–233 while the norm grows by 4–185.
- **Roughly proportional to the norm.** The slope is 0.95–2.00. The closest to exact proportionality are SmolLM2 362M, SmolLM2 135M, Qwen3 596M.
- **The norm acts as an inverse temperature.** Multiplying x by c multiplies every logit by c: the distribution is the same one at temperature 1/c, and a power law r^(−s) becomes r^(−cs). Read without its final normalisation, the residual stream would therefore become more and more confident just because it grows. The final norm removes exactly this effect. That is why the lens exponent of section 2 stays between 0.7 and 5.0 after block 1, and below 2.5 except in SmolLM2 135M.
- **Slopes above 1** mean the exponent grows faster than the norm: the direction of the vector becomes more peaked too.

## Per model

| Model | L | vocabulary | s after block 1 | s mid-depth | s before last block | s at output | p₁ fitted (output) | median R² | slope of s vs norm (direct) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 124M | 12 | 50,257 | 1.48 | 1.76 | 2.07 | 1.31 | 0.15 | 0.977 | 1.19 |
| GPT-2 355M | 24 | 50,257 | 0.90 | 1.48 | 1.62 | 1.36 | 0.16 | 0.982 | 2.00 |
| GPT-2 774M | 36 | 50,257 | 1.25 | 1.07 | 1.45 | 1.43 | 0.17 | 0.979 | 1.32 |
| GPT-2 1.6B | 48 | 50,257 | 0.91 | 1.07 | 1.50 | 1.46 | 0.17 | 0.978 | 1.43 |
| SmolLM2 135M | 30 | 49,152 | 2.85 | 4.67 | 1.87 | 1.50 | 0.18 | 0.990 | 0.95 |
| SmolLM2 362M | 32 | 49,152 | 1.28 | 1.58 | 1.57 | 1.56 | 0.18 | 0.982 | 1.03 |
| SmolLM2 1.7B | 24 | 49,152 | 2.37 | 2.41 | 1.65 | 1.65 | 0.19 | 0.987 | 1.19 |
| Qwen2.5 494M | 24 | 151,936 | 1.14 | 1.06 | 1.42 | 1.56 | 0.18 | 0.984 | 1.13 |
| Qwen2.5 1.5B | 28 | 151,936 | 1.33 | 1.23 | 1.89 | 1.68 | 0.18 | 0.974 | 1.38 |
| Qwen3 596M | 28 | 151,936 | 1.40 | 1.44 | 1.72 | 1.57 | 0.19 | 0.982 | 1.07 |
| Qwen3 1.7B | 28 | 151,936 | 1.34 | 1.25 | 1.82 | 1.66 | 0.18 | 0.980 | 1.11 |
| Qwen3.5 752M | 24 | 248,320 | 1.05 | 0.80 | 1.30 | 1.54 | 0.21 | 0.980 | 1.17 |
| Qwen3.5 1.9B | 24 | 248,320 | 1.05 | 0.69 | 1.54 | 1.59 | 0.21 | 0.975 | 1.21 |

## Caveats

- **The logit lens is a reading, not the model's belief.** Intermediate vectors are not trained to be read by the output embedding (see the caveats of [certainty/](../certainty/README.md)).
- **Vocabularies differ.** They range from 49k to 248k tokens, so ranks are not the same objects across families. The fit range (1–1000) stays far from the vocabulary size.
- **The profiles average over positions,** using the mean of log p. Individual positions can be much flatter or steeper; the fits are made per position and then averaged.
- **Only 13 models,** those up to 2B parameters.

## Data and reproduction

- `summary.csv` has one row per model; `fits.csv` has s, its interval, a, R² and the RMS norm for every model, lens, rank range and layer.
- **Raw profiles (local, not versioned):** `runs/*_logit_ranks_*/models/*/logit_ranks.npz`, log p at about 64 log-spaced ranks for every layer and position.
- **To reproduce:** run `prenorm-logit-ranks --all-local --max-params 2.1` (or without `--max-params` for all 20), then `prenorm-logit-ranks-report`.
