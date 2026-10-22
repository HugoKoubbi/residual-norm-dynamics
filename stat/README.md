# What happens to a token's vector as it goes through the layers

Each word piece (token) is represented inside a language model by a vector, which every layer modifies. We measured how long that vector is, ‖x_t‖, after each layer t, in **20 open models** (GPT-2, SmolLM2/3, Qwen2.5, Qwen3, Qwen3.5, Mistral; 124M to 9B parameters) on the same 64 Wikipedia texts. This page says, as simply as possible, what pattern these lengths follow.

![overview](figures/overview.png)

## The main result

> ### Inside every model, each layer multiplies the length of a token's vector by a roughly constant factor, and that factor changes twice: **fast at the start, slow in the middle, fast again at the end.**

In a formula, with t the layer and λ the growth rate of the current phase:

$$\Large \|x_{t+1}\| \;\approx\; e^{\lambda}\,\|x_t\|$$

$$\Large \lambda = \begin{cases} \lambda_1 & \text{start (before } \tau_1) \\ \lambda_2 & \text{middle (between } \tau_1 \text{ and } \tau_2) \\ \lambda_3 & \text{end (after } \tau_2) \end{cases}$$

Equivalently, log ‖x_t‖ is made of **three straight line segments** when plotted against t.

## Typical values (median over the 20 models)

| | ① start | ② middle | ③ end |
| --- | :---: | :---: | :---: |
| **growth per layer** | **+16%** | **+5%** | **+18%** |
| half of the models are between | +9% and +21% | +3% and +9% | +14% and +23% |
| where in the network | first 25% of the layers | 25% → 66% | last 34% |

In plain words:

- **The first layer is special.** It multiplies the length by **×11** in median (from ×0.8 to ×35 depending on the model), and is left out of the fit.
- **Then come three phases.** A fast start, a long, slow middle that covers about 41% of the network, and a fast end.
- **The pattern is common.** In **16 of 20 models** the middle phase is the slowest.
- **The growth adds up.** Between layer 2 and the second-to-last layer, the length grows by **×17** in median (×4 to ×137).

## Within each model family: one shared shape

Implementations differ between families (normalisation details, attention variants, training data), so a single law for all models is a lot to ask. Within a family only the size changes, which makes it possible to ask a sharper question: how does the shape change when the same recipe is made deeper?

> ### Within a family, every size follows the same three-phase shape on the relative-depth axis s = t/L. A size only adds its own level and its own amount of growth:

$$\Large \log\|x_t\| \;\approx\; a_m + c_m \, g_{\text{family}}\!\left(\frac{t}{L}\right)$$

Here g_family is made of three straight segments (the three phases), with its breakpoints shared by all sizes of the family.

**The test:** for each family, the shape was refitted without one size and used to predict that size, adjusting only its level and amplitude. Over the 18 sizes in 5 families, the held-out R² is **0.985** in median (worst size: 0.924). This is about as good as using the curve shared by all other models of any family (0.984), so the family description is not more accurate. Its value is that it is simple (three segments with shared breakpoints) and shows how the phases scale with depth.

| Family | sizes (layers L) | where the phases change | held-out R² (median, worst size) |
| --- | --- | --- | :---: |
| GPT-2 | 124M (12), 355M (24), 774M (36), 1.6B (48) | 26% of the depth, 74% of the depth | **0.971**, 0.924 |
| SmolLM2 | 135M (30), 362M (32), 1.7B (24) | layer 6, 66% of the depth | **0.993**, 0.985 |
| Qwen2.5 | 494M (24), 1.5B (28), 3.1B (36), 7.6B (28) | 28% of the depth, 70% of the depth | **0.985**, 0.980 |
| Qwen3 | 596M (28), 1.7B (28), 4B (36) | layer 13, 54% of the depth | **0.985**, 0.941 |
| Qwen3.5 | 752M (24), 1.9B (24), 4.2B (32), 9B (32) | 20% of the depth, 52% of the depth | **0.984**, 0.944 |

What the families agree on:

- **The fast end phase starts at a fixed fraction of the depth** in **5 of 5 families**. Putting it at a fixed layer number instead is clearly worse in every one of them (ΔAICc ≥ 33; above 10 counts as strong evidence). The fraction differs between families, but within a family it does not change with size (`family_variants.png`).
- **The end of the fast start phase is less regular.** It sits at a fixed fraction of the depth in 3 families and at a fixed layer number in the other 2.
- **Total growth against depth.** Across sizes of the same family, the amplitude c_m grows with depth with a slope of +0.29 [+0.00, +0.73] (log-log). This is consistent with something in between the two simple cases: deeper sizes grow somewhat more in total, but much less than in proportion to their number of layers (slope 0 would be the same growth per unit of relative depth, slope 1 the same growth per layer). See `family_amplitude.png`.
- **The squared velocity (update size) behaves the same way.** One shared shape per family predicts each held-out size with R² = 0.940 in median.

## Across all families: a universal curve? (layer index rescaled to between 0 and 1)

Instead of the layer number t, use the position in the network **s = t / L**, which goes from 0 (input) to 1 (output). If models of different depths then follow the same curve, the pattern is *universal in relative depth*.

> ### After rescaling depth to [0, 1], the norm curves of all 20 models nearly coincide, up to their overall level and their total amount of growth:

$$\Large \log\|x_t\| \;\approx\; a_m + c_m \, G\!\left(\frac{t}{L}\right)$$

- **One curve G for all models.** It is learned from the data.
- **Two numbers per model:** a_m is the model's overall level and c_m its total amount of growth.

**How we tested it:** G was rebuilt from 19 models and used to predict the 20th, for each model in turn. With depth rescaled, the held-out model's norm curve is predicted with **R² = 0.984**; aligning layers by their absolute number instead gives R² = 0.969.

- **Rescaling helps for most models.** It does better for 15 of 20 models (sign test p = 0.041).
- **The gap is largest when only the level is fitted:** R² 0.91 rescaled vs 0.84 absolute; rescaling does better for 14 of 20 models (p = 0.12).

| Curve | held-out R², rescaled s = t/L | held-out R², absolute layer t | rescaled better in |
| --- | :---: | :---: | :---: |
| log median ‖x_t‖ | **0.98** | 0.97 | 15/20 (p = 0.041) |
| log mean ‖Δx‖²/d | **0.89** | 0.87 | 10/20 (p = 1) |
| log median ‖Δx̂‖ | **0.58** | 0.46 | 9/20 (p = 0.82) |
| log median ‖Δx‖/‖x‖ | **0.30** | 0.29 | 7/20 (p = 0.26) |
| median cos(x, Δx) | **0.63** | 0.42 | 15/20 (p = 0.041) |

Rescaling depth makes models agree significantly better (sign test p < 0.05) for: log median ‖x_t‖, median cos(x, Δx). For the others, both alignments do about equally well.

**How to read the y-axis of the universality figure.** Each model's curve is shifted and stretched, and only that, so that it best matches the shared curve G (the thick black line). All models then sit on G's scale: **0 is G's lowest value and 1 its highest**. For the norm this reads as the *fraction of the total (log-)growth already done*: 0.5 means half of the growth between the start and the end of the network has happened. If a model's thin line lies on the thick line, that model follows the shared shape.

![universality](figures/universality.png)

**Which parts of the three phases are universal across families?** For each fitted parameter, we check how it changes with the number of layers L across the 20 models:

| Parameter | slope against L (log-log) | 95% interval | reading |
| --- | :---: | :---: | --- |
| end of the start phase τ1 | -0.19 | [-1.13, +0.48] | no trend with L → about the same **layer number** |
| start of the end phase τ2 | +1.06 | [+0.74, +1.63] | grows ∝ L → about the same **fraction of the depth** |
| start-phase rate λ1 | +0.61 | [-0.36, +1.95] | no trend with L in per-layer units (values still vary between models) |
| middle-phase rate λ2 | -0.60 | [-1.64, +2.43] | undetermined (compatible with both or neither) |
| end-phase rate λ3 | -0.82 | [-1.56, -0.55] | falls ∝ 1/L → about the same growth **per unit of relative depth** |

- **Start of the end phase (τ2).** It sits at a fixed fraction of the depth: about 66% of the layers (slope +1.06).
- **End of the start phase (τ1).** It does not move with L: the start phase lasts about 7 layers whatever the depth.
- **End-phase rate (λ3).** It shrinks roughly like 1/L (slope -0.82), so the growth accumulated per unit of relative depth is similar across models.

In short:

> ### On a depth axis rescaled to [0, 1], the models share one picture: a short start of fixed length (about 7 layers), a slow middle, and a fast end that begins at a fixed fraction (about 66%) of the network.

The models also differ in width, data and training, so this is a regularity across these 20 checkpoints, not a controlled scaling law.

### Direction change and relative step: accumulate them along depth

Per layer, the rotation ‖Δx̂‖ and the relative step ‖Δx‖/‖x‖ jump up and down from one layer to the next, differently in every model, so no shared curve predicts them well (held-out R² 0.58 and 0.30). Adding them up along depth keeps the trend and averages out the jumps:

> ### Accumulated along depth, the total angle a token's vector has turned and the total relative change it has accumulated follow one shared trend in relative depth. Part of this agreement is mechanical; see the last column of the table.

$$\Large \log \sum_{k=2}^{t} \theta_k \;\approx\; a_m + c_m\, G_\theta\!\left(\frac{t}{L}\right), \qquad \log \sum_{k=2}^{t} \frac{\|\Delta x_k\|}{\|x_{k-1}\|} \;\approx\; a'_m + c'_m\, G_{\mathrm{rel}}\!\left(\frac{t}{L}\right)$$

Here θ_k is the angle between x_(k−1) and x_k, computed per token and then taken as the median over tokens.

| Quantity | held-out R², rescaled | held-out R², absolute layer | beyond the simplest trend (rescaled) | rescaled better in |
| --- | :---: | :---: | :---: | :---: |
| log median ‖Δx̂‖ per layer (original) | 0.576 | 0.461 | 0.00 | 9/20 (p = 0.82) |
| log mean angle per layer | 0.548 | 0.490 | 0.02 | 9/20 (p = 0.82) |
| log total angle turned since layer 2 Σθ (median over tokens) | 0.999 | 0.997 | 0.40 | 15/20 (p = 0.041) |
| total angle turned Σθ (linear) | 0.998 | 0.998 | 0.39 | 11/20 (p = 0.82) |
| log median ‖Δx‖/‖x‖ per layer (original) | 0.304 | 0.291 | 0.12 | 7/20 (p = 0.26) |
| log mean ‖Δx‖/‖x‖ | 0.327 | 0.378 | 0.15 | 8/20 (p = 0.5) |
| log accumulated relative step Σ‖Δx‖/‖x‖ since layer 2 | 0.997 | 0.993 | 0.29 | 17/20 (p = 0.0026) |
| accumulated relative step (linear) | 0.998 | 0.998 | 0.25 | 12/20 (p = 0.5) |
| log path length / current norm Σ‖Δx‖ / ‖x_t‖ | 0.956 | 0.918 | 0.89 | 12/20 (p = 0.5) |
| path length / current norm (linear) | 0.913 | 0.798 | 0.79 | 14/20 (p = 0.12) |

- **Accumulating reveals a shared trend.** The total angle Σθ (log) reaches held-out R² **0.999** and the accumulated relative step **0.997**, against 0.58 and 0.30 per layer.
- **How much of the shape is really shared?** Beyond a steady accumulation, the shared curve explains 40% of what is left for the total angle and 29% for the accumulated relative step: the rate of rotation does change along depth in a common way, but only partly. Aligned by absolute layer instead, the shared curve explains nothing beyond steady accumulation (-0.06 and -0.11), so this shared curvature only exists on the relative-depth axis.
- **The most genuinely shared shape is path length divided by the current norm,** Σ‖Δx‖/‖x_t‖. It would stay near 1 if all updates pointed the same way, and grows when they zigzag. Its shared curve explains 89% of what a straight line misses (held-out R² 0.956). Rescaled depth is not significantly better than absolute layers for it.
- **Relative depth matters here too.** Rescaling depth makes models agree significantly better for: log total angle turned since layer 2, log accumulated relative step.
- **Part of that R² is mechanical.** Adding up roughly constant steps gives smooth curves that are easy to match once level and amplitude are fitted. The 'beyond the simplest trend' column is the honest test: the share of what the simplest trend misses that the shared curve explains (1 = all of it, 0 = nothing). The simplest trend is a straight line for per-layer and linear-scale quantities, and a steady accumulation Σ ∝ (t − 1)^c for the log-scale accumulated ones.
- **Means do not help.** Mean instead of median per layer is about as noisy as the original.

![universality_alt](figures/universality_alt.png)

### The same comparison in plain units

The figures above put every model on the scale of the shared curve, which requires fitting a level and an amplitude for each model. The next two figures fit **nothing**: each curve is the measured quantity, in units that can be read directly.

![universality_readable](figures/universality_readable.png)

**How to read the y-axes.**

- **Norm:** the share of the model's total norm growth already done at that depth (in log, between block 2 and block L−1). 50% means half of the growth has happened. This is the idea of 'position on the shared curve', but computed from each model alone.
- **Squared speed:** the size of the update ‖Δx‖²/d divided by its typical value in the same model; 2 means twice as large as usual for that model. Log scale.
- **Angle:** how many degrees a typical token turns in one layer.
- **Update size:** the length of one layer's update as a percentage of the token's own length.
- **Direction of the update:** cos(x, Δx). At 0 the update is perpendicular to the token, so it only rotates it; when positive, the update also makes it longer.
- **Thick line and grey band:** the median and the middle half of the models at each depth.
- **The panel title** gives the 'gap to the other models', in the units of the axis. For each model, it is the median distance between its curve and the median of the other models at the same depth; the title shows the median of that gap over the models. The smaller it is, the more the models agree.

![universality_alt_readable](figures/universality_alt_readable.png)

**How to read the y-axes.**

- **Total angle:** in degrees, since block 2, and as a share of the model's own total (100% at block L−1).
- **All the updates added up:** relative to the token's length (1 = updates totalling one token length), and as a share of the total.
- **Distance travelled:** divided by the token's current length.

**How much do the models agree?** Typical gap between a model and the other models, in the units of each axis (×: a factor, for the log-scale quantity):

| Quantity | Rescaled depth s = t/L | Absolute layer t | Models agree better in |
| --- | --- | --- | --- |
| Norm: share of the total growth already done | 5.9 points | 5.5 points | about the same |
| Squared speed of the update ‖Δx‖²/d | ×1.36 | ×1.83 | rescaled depth |
| Angle turned in one layer | 4.2° | 4.4° | about the same |
| Size of one layer's update | 8.1 points | 6.9 points | absolute layer |
| Direction of the update | 0.112 | 0.119 | about the same |
| Total angle turned since block 2 | 71.4° | 46.6° | absolute layer |
| Share of the total turning already done | 1.3 points | 7.0 points | rescaled depth |
| All the updates added up, relative to the token | 0.888 | 1.010 | rescaled depth |
| Share of all the updates already done | 2.8 points | 5.7 points | rescaled depth |
| Distance travelled / current length | 0.582 | 0.555 | about the same |

**What the table says.**

- **Better in rescaled depth:** squared speed of the update ‖Δx‖²/d; share of the total turning already done; all the updates added up, relative to the token; share of all the updates already done.
- **Better in absolute layers:** size of one layer's update; total angle turned since block 2.
- **About the same (within 10%):** norm: share of the total growth already done; angle turned in one layer; direction of the update; distance travelled / current length.
- **Neither alignment wins across the board without fitting.**
- **One clear case: the total angle turned.** It agrees better by absolute layer (46.6° vs 71.4°). A layer turns a typical token by a similar number of degrees in models of different depths (typical gap 4.2° around a median of about 20° per layer; lower in GPT-2, about 10°, for all its sizes). So the total depends on how many layers have been applied, not on the fraction of the depth.
- **Shape versus level.** These raw comparisons mix the *shape* of a curve with its *level*, which differs between families (for example, GPT-2 turns tokens by fewer degrees per layer than the other families). The fitted comparison above removes each model's level and amplitude, so it is the test of whether the *shapes* are universal.

**Read the 'share' rows mainly for their shape.** Shares end at 100% at each model's own last block, so in absolute layers the end points of models of different depths differ by construction. The informative part of those rows is the *shape* in the top row: where along the relative depth the growth or the turning happens.

## How good is this description?

- **The three phases predict the curve well.** Leaving one layer out, refitting and predicting it, the error is about **5%** of the length in median (R² = 0.998).
- **A single power law fits poorly.** ‖x_t‖ ∝ t^α, a straight line in log-log, gets about 36% error (R² = 0.79).
- **Fifteen shapes were compared.** They include power laws, exponentials, logarithms, polynomials and stretched exponentials. Three exponential phases came out best: lowest AICc, a score that penalises extra parameters. See `form_comparison.png` below.

## The other quantities

| Quantity | What it measures | Same three-phase description | Typical change per layer: start / middle / end |
| --- | --- | --- | --- |
| squared velocity ‖x_(t+1) − x_t‖² | how big each layer's update is | yes, R² = 0.98 | +11% / +13% / **+36%** |
| direction change ‖x̂_(t+1) − x̂_t‖ | how much each layer rotates the vector | roughly, R² = 0.82 | −4% / +3% / −2% |
| relative step ‖Δx‖/‖x‖ | update size compared with the vector's length | roughly, R² = 0.81 | −5% / +6% / ≈0% |

- **Updates grow along the network, fastest at the end.** This is consistent with the norm speeding up in its last phase.
- **Rotation and relative step stay nearly constant.** They change by only a few percent per layer, in either direction. Their layer-to-layer ups and downs are larger than any smooth trend, so their curves are best read directly in `fit_direction.png` and `fit_relstep.png`.

## End-of-network quantities across models of different depths

- **These comparisons are weak evidence.** For quantities measured once per model (final norm, total growth, total angle turned), there are only 3–4 sizes per family, and width, data and training also change with depth.
  - Most slopes against L are compatible with zero; 6 of 24 family/quantity fits exclude zero.
  - See `depth_relation.png` and its table below.

## What this does *not* say

- **It is not a law for infinitely deep networks.** It describes these trained models over their own layers.
- **Exponential phases are not instability.** Normalisation layers rescale the vector before every sub-layer, so a long residual vector is not by itself a problem.
- **The typical token, not the outliers.** The first token of each text, which has a much larger norm, is excluded. The statistics are medians over all the other tokens.

## Glossary

| Term | Meaning |
| --- | --- |
| token vector x_t | the hidden representation of one token after t layers (the residual stream) |
| norm ‖x_t‖ | the length of that vector |
| L | number of layers of the model |
| λ (growth rate) | in a phase, each layer multiplies the norm by e^λ; λ = 0.05 means +5% per layer |
| τ1, τ2 (breakpoints) | the layers where the growth rate changes |
| R² | share of the curve's variation captured by the fit (1 = perfect) |
| leave-one-out error | refit without one layer and predict it; the typical relative error |
| AICc | a fit score that rewards accuracy and penalises extra parameters (lower is better) |
| s = t/L (relative depth) | position in the network, from 0 (input) to 1 (output) |
| universal curve G | the shape shared by all models once depth is rescaled; each model only adds its own level and amplitude |
| held-out R² | how well G, built without a model, predicts that model's curve |
| sign test | counts the models for which rescaling does better; p < 0.05 means unlikely to be chance |

---

# Technical details

Which functional form describes each per-layer curve, and how its parameters relate to depth, for the 20 checkpoints measured on the Mac. Produced by `prenorm-stat` from the saved per-token arrays; no model is re-run. The method is in the docstring of [`src/prenorm_probe/stat.py`](../src/prenorm_probe/stat.py).

## Result in one paragraph

Fifteen candidate forms were compared on every curve of every model. The single power law (log-log) ranks near the bottom: median R² 0.79, 0.56, 0.53, 0.34 for norm, velocity, direction and relative step.

The best form is **three exponential regimes**: log y piecewise linear in t with two breakpoints, i.e. a constant per-block growth rate λ in each of three depth ranges. It has the lowest median ΔAICc for every curve and is the AICc-best form for more models than any other (11, 8, 11, 12 of 20 for the four curves). Its median leave-one-out error is the lowest for: velocity, relstep.

Median results with this form:

- **Norm:** R² = 0.998, leave-one-layer-out error 0.053 in log y (~5% relative).
- **Squared velocity:** R² = 0.980.
- **Direction change:** R² = 0.819; error 0.113, against a neighbour-interpolation floor of 0.066.
- **Relative step:** R² = 0.810; error 0.141, against a floor of 0.094.

For direction change and relative step, the remaining error is layer-to-layer structure that no smooth form captures. For direction, the leave-one-out error is 0.113 with three regimes and 0.112 with two, so the extra regime mainly raises R² rather than prediction.

- **Uncertainty.** 95% bootstrap intervals over the 64 texts (B = 400, seed 0), with the breakpoint search redone in every replicate.
- **Tokens.** Position-0 tokens are excluded.
- **Interpretation.** These describe finite checkpoints over their own layers. They are not limits as L → ∞, and an exponential regime is not evidence of explosion.

## Figures

### Overview: three phases of norm growth in all models

![Overview: three phases of norm growth in all models](figures/overview.png)

[PDF](figures/overview.pdf)

### Within each family: one shared shape in relative depth (norm)

![Within each family: one shared shape in relative depth (norm)](figures/family_fits_norm.png)

[PDF](figures/family_fits_norm.pdf)

### Within each family: fixed fractions of depth or fixed layers?

![Within each family: fixed fractions of depth or fixed layers?](figures/family_variants.png)

[PDF](figures/family_variants.pdf)

### Within each family: total growth against depth

![Within each family: total growth against depth](figures/family_amplitude.png)

[PDF](figures/family_amplitude.pdf)

### Within each family: one shared shape in relative depth (squared velocity)

![Within each family: one shared shape in relative depth (squared velocity)](figures/family_fits_velocity.png)

[PDF](figures/family_fits_velocity.pdf)

### Universality across all models: curves after rescaling depth to [0, 1]

![Universality across all models: curves after rescaling depth to [0, 1]](figures/universality.png)

[PDF](figures/universality.pdf)

### Universality: rescaled depth vs absolute layer, model by model

![Universality: rescaled depth vs absolute layer, model by model](figures/universality_scores.png)

[PDF](figures/universality_scores.pdf)

### Universality of accumulated direction change and relative step

![Universality of accumulated direction change and relative step](figures/universality_alt.png)

[PDF](figures/universality_alt.pdf)

### Accumulated quantities: rescaled depth vs absolute layer, model by model

![Accumulated quantities: rescaled depth vs absolute layer, model by model](figures/universality_alt_scores.png)

[PDF](figures/universality_alt_scores.pdf)

### Which regime parameters are the same in relative depth

![Which regime parameters are the same in relative depth](figures/parameter_scaling.png)

[PDF](figures/parameter_scaling.pdf)

### Which functional form fits best (15 candidates, 4 curves)

![Which functional form fits best (15 candidates, 4 curves)](figures/form_comparison.png)

[PDF](figures/form_comparison.pdf)

### The three regimes of every model, in relative depth

![The three regimes of every model, in relative depth](figures/regimes.png)

[PDF](figures/regimes.pdf)

### Token norm: three exponential regimes

![Token norm: three exponential regimes](figures/fit_norm.png)

[PDF](figures/fit_norm.pdf)

### Mean squared velocity: three exponential regimes

![Mean squared velocity: three exponential regimes](figures/fit_velocity.png)

[PDF](figures/fit_velocity.pdf)

### Direction change: three exponential regimes

![Direction change: three exponential regimes](figures/fit_direction.png)

[PDF](figures/fit_direction.pdf)

### Relative step size: three exponential regimes

![Relative step size: three exponential regimes](figures/fit_relstep.png)

[PDF](figures/fit_relstep.pdf)

### Local growth rate of the norm per block

![Local growth rate of the norm per block](figures/local_rate_norm.png)

[PDF](figures/local_rate_norm.pdf)

### Alignment of each update with the residual

![Alignment of each update with the residual](figures/alignment.png)

[PDF](figures/alignment.pdf)

### End-of-depth quantities and regime parameters against the model's depth L

![End-of-depth quantities and regime parameters against the model's depth L](figures/depth_relation.png)

[PDF](figures/depth_relation.pdf)

## Form comparison: median ‖x_t‖

| Form | params | median R² (log y) | best AICc | median ΔAICc | median leave-one-out error | median extrapolation error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| power law  (log y ~ log t) | 2 | 0.792 | 0/20 | 114.7 | 0.363 | 0.864 |
| exponential  (log y ~ t) | 2 | 0.949 | 0/20 | 76.2 | 0.192 | 0.474 |
| logarithmic  (y ~ log t) | 2 | -0.709 | 0/20 | 98.8 | 0.335 | 0.604 |
| linear  (y ~ t) | 2 | 0.256 | 0/20 | 151.2 | 0.436 | 0.469 |
| power × exponential  (log y ~ log t + t) | 3 | 0.965 | 0/20 | 66.7 | 0.177 | 0.482 |
| quadratic in log-log | 3 | 0.937 | 0/20 | 87.2 | 0.281 | 0.619 |
| quadratic exponential  (log y ~ t + t²) | 3 | 0.977 | 0/20 | 54.5 | 0.122 | 0.460 |
| stretched exponential  (log y ~ t^c) | 3 | 0.976 | 0/20 | 55.2 | 0.126 | 0.534 |
| cubic in log t | 4 | 0.982 | 0/20 | 52.2 | 0.224 | 0.422 |
| cubic in t | 4 | 0.994 | 1/20 | 37.3 | 0.083 | 0.575 |
| 2 power-law regimes (break in log t) | 4 | 0.995 | 3/20 | 24.9 | 0.071 | 0.279 |
| 2 exponential regimes (break in t) | 4 | 0.993 | 0/20 | 34.5 | 0.085 | 0.350 |
| power law, then exponential | 4 | 0.996 | 1/20 | 23.3 | 0.065 | 0.254 |
| 3 power-law regimes (2 breaks in log t) | 6 | 0.998 | 4/20 | 6.5 | 0.051 | 0.214 |
| **3 exponential regimes (2 breaks in t)** | 6 | 0.998 | 11/20 | 0.0 | 0.053 | 0.178 |
| *neighbour interpolation (floor)* | – | – | – | – | 0.026 | – |

## Form comparison: mean ‖x_t − x_(t−1)‖² / d

| Form | params | median R² (log y) | best AICc | median ΔAICc | median leave-one-out error | median extrapolation error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| power law  (log y ~ log t) | 2 | 0.561 | 0/20 | 56.7 | 0.931 | 1.987 |
| exponential  (log y ~ t) | 2 | 0.785 | 0/20 | 38.6 | 0.633 | 1.330 |
| logarithmic  (y ~ log t) | 2 | -1.260 | 0/20 | 64.6 | 3.066 | n/a |
| linear  (y ~ t) | 2 | -0.936 | 0/20 | 60.2 | 2.812 | n/a |
| power × exponential  (log y ~ log t + t) | 3 | 0.856 | 0/20 | 28.4 | 0.521 | 0.967 |
| quadratic in log-log | 3 | 0.791 | 1/20 | 40.7 | 0.759 | 1.416 |
| quadratic exponential  (log y ~ t + t²) | 3 | 0.915 | 1/20 | 23.0 | 0.405 | 0.818 |
| stretched exponential  (log y ~ t^c) | 3 | 0.930 | 1/20 | 22.1 | 0.401 | 0.876 |
| cubic in log t | 4 | 0.918 | 1/20 | 18.2 | 0.615 | 0.832 |
| cubic in t | 4 | 0.941 | 0/20 | 21.1 | 0.420 | 2.880 |
| 2 power-law regimes (break in log t) | 4 | 0.942 | 3/20 | 5.4 | 0.426 | 0.774 |
| 2 exponential regimes (break in t) | 4 | 0.951 | 0/20 | 10.8 | 0.382 | 1.166 |
| power law, then exponential | 4 | 0.943 | 0/20 | 10.0 | 0.393 | 0.940 |
| 3 power-law regimes (2 breaks in log t) | 6 | 0.976 | 5/20 | 2.6 | 0.303 | 0.679 |
| **3 exponential regimes (2 breaks in t)** | 6 | 0.980 | 8/20 | 1.5 | 0.299 | 0.754 |
| *neighbour interpolation (floor)* | – | – | – | – | 0.163 | – |

## Form comparison: median ‖x̂_t − x̂_(t−1)‖

| Form | params | median R² (log y) | best AICc | median ΔAICc | median leave-one-out error | median extrapolation error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| power law  (log y ~ log t) | 2 | 0.526 | 0/20 | 16.3 | 0.129 | 0.130 |
| exponential  (log y ~ t) | 2 | 0.501 | 0/20 | 13.8 | 0.129 | 0.146 |
| logarithmic  (y ~ log t) | 2 | 0.499 | 0/20 | 17.0 | 0.132 | 0.146 |
| linear  (y ~ t) | 2 | 0.481 | 0/20 | 14.1 | 0.131 | 0.159 |
| power × exponential  (log y ~ log t + t) | 3 | 0.650 | 0/20 | 12.9 | 0.128 | 0.204 |
| quadratic in log-log | 3 | 0.656 | 0/20 | 12.0 | 0.125 | 0.176 |
| quadratic exponential  (log y ~ t + t²) | 3 | 0.539 | 0/20 | 12.9 | 0.129 | 0.282 |
| stretched exponential  (log y ~ t^c) | 3 | 0.576 | 1/20 | 15.7 | 0.121 | 0.178 |
| cubic in log t | 4 | 0.669 | 3/20 | 9.1 | 0.142 | 0.210 |
| cubic in t | 4 | 0.627 | 0/20 | 11.7 | 0.130 | 0.940 |
| 2 power-law regimes (break in log t) | 4 | 0.670 | 0/20 | 11.8 | 0.126 | 0.354 |
| 2 exponential regimes (break in t) | 4 | 0.709 | 2/20 | 10.6 | 0.112 | 0.404 |
| power law, then exponential | 4 | 0.671 | 1/20 | 11.5 | 0.124 | 0.406 |
| 3 power-law regimes (2 breaks in log t) | 6 | 0.795 | 2/20 | 4.2 | 0.124 | 0.351 |
| **3 exponential regimes (2 breaks in t)** | 6 | 0.819 | 11/20 | 0.0 | 0.113 | 0.424 |
| *neighbour interpolation (floor)* | – | – | – | – | 0.066 | – |

## Form comparison: median ‖x_t − x_(t−1)‖ / ‖x_(t−1)‖

| Form | params | median R² (log y) | best AICc | median ΔAICc | median leave-one-out error | median extrapolation error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| power law  (log y ~ log t) | 2 | 0.342 | 0/20 | 19.5 | 0.203 | 0.292 |
| exponential  (log y ~ t) | 2 | 0.211 | 0/20 | 22.2 | 0.206 | 0.342 |
| logarithmic  (y ~ log t) | 2 | 0.223 | 0/20 | 20.0 | 0.207 | 0.322 |
| linear  (y ~ t) | 2 | 0.147 | 0/20 | 23.3 | 0.214 | 0.399 |
| power × exponential  (log y ~ log t + t) | 3 | 0.530 | 0/20 | 17.2 | 0.169 | 0.314 |
| quadratic in log-log | 3 | 0.524 | 0/20 | 18.2 | 0.171 | 0.235 |
| quadratic exponential  (log y ~ t + t²) | 3 | 0.455 | 0/20 | 18.3 | 0.175 | 0.578 |
| stretched exponential  (log y ~ t^c) | 3 | 0.351 | 1/20 | 21.5 | 0.184 | 0.262 |
| cubic in log t | 4 | 0.559 | 0/20 | 16.1 | 0.190 | 0.331 |
| cubic in t | 4 | 0.570 | 1/20 | 12.5 | 0.172 | 1.099 |
| 2 power-law regimes (break in log t) | 4 | 0.581 | 1/20 | 16.0 | 0.163 | 0.431 |
| 2 exponential regimes (break in t) | 4 | 0.601 | 0/20 | 12.8 | 0.162 | 0.478 |
| power law, then exponential | 4 | 0.579 | 1/20 | 15.7 | 0.160 | 0.527 |
| 3 power-law regimes (2 breaks in log t) | 6 | 0.785 | 4/20 | 2.8 | 0.152 | 0.468 |
| **3 exponential regimes (2 breaks in t)** | 6 | 0.810 | 12/20 | 0.0 | 0.141 | 0.536 |
| *neighbour interpolation (floor)* | – | – | – | – | 0.094 | – |

## Norm regimes per model (three exponential regimes; 95% bootstrap intervals)

| Model | L | dtype | λ1 per block | λ2 per block | λ3 per block | τ1/L | τ2/L | R² | LOO error |
| --- | ---: | --- | --- | --- | --- | --- | --- | ---: | ---: |
| GPT-2 124M | 12 | float32 | +0.086 [+0.085, +0.087] | +0.155 [+0.153, +0.157] | +0.303 [+0.302, +0.305] | 0.58 [0.58, 0.58] | 0.75 [0.75, 0.75] | 0.998 | 0.067 |
| GPT-2 355M | 24 | float32 | +0.041 [+0.041, +0.042] | +0.114 [+0.112, +0.116] | +0.295 [+0.292, +0.299] | 0.67 [0.67, 0.67] | 0.88 [0.88, 0.88] | 0.998 | 0.049 |
| GPT-2 774M | 36 | float32 | +0.154 [+0.151, +0.157] | +0.053 [+0.052, +0.054] | +0.131 [+0.129, +0.153] | 0.11 [0.11, 0.11] | 0.83 [0.83, 0.86] | 0.998 | 0.060 |
| GPT-2 1.6B | 48 | float32 | +0.215 [+0.211, +0.219] | +0.048 [+0.047, +0.049] | +0.119 [+0.102, +0.122] | 0.08 [0.08, 0.08] | 0.90 [0.88, 0.90] | 0.999 | 0.035 |
| SmolLM2 135M | 30 | float32 | +0.082 [+0.081, +0.084] | +0.042 [+0.041, +0.050] | +0.141 [+0.141, +0.148] | 0.33 [0.30, 0.33] | 0.63 [0.63, 0.67] | 0.998 | 0.044 |
| SmolLM2 362M | 32 | float32 | +0.095 [+0.092, +0.099] | +0.050 [+0.044, +0.051] | +0.166 [+0.156, +0.167] | 0.25 [0.25, 0.28] | 0.69 [0.66, 0.69] | 0.999 | 0.032 |
| SmolLM2 1.7B | 24 | float32 | +0.294 [+0.292, +0.295] | +0.079 [+0.078, +0.079] | +0.231 [+0.229, +0.233] | 0.25 [0.25, 0.25] | 0.62 [0.62, 0.62] | 0.998 | 0.070 |
| SmolLM3 3.1B | 36 | float32 | +0.053 [+0.051, +0.053] | +0.021 [+0.020, +0.027] | +0.087 [+0.086, +0.089] | 0.31 [0.31, 0.31] | 0.53 [0.53, 0.56] | 0.997 | 0.044 |
| Qwen2.5 494M | 24 | float32 | +0.104 [+0.103, +0.106] | +0.030 [+0.029, +0.030] | +0.184 [+0.184, +0.185] | 0.29 [0.29, 0.29] | 0.62 [0.62, 0.62] | 0.997 | 0.053 |
| Qwen2.5 1.5B | 28 | float32 | +0.172 [+0.170, +0.234] | +0.030 [+0.030, +0.038] | +0.187 [+0.186, +0.205] | 0.18 [0.14, 0.18] | 0.68 [0.68, 0.71] | 0.998 | 0.050 |
| Qwen2.5 3.1B | 36 | float32 | +0.089 [+0.088, +0.095] | +0.027 [+0.027, +0.029] | +0.198 [+0.196, +0.199] | 0.33 [0.31, 0.33] | 0.75 [0.75, 0.75] | 0.998 | 0.042 |
| Qwen2.5 7.6B | 28 | bfloat16 | +0.170 [+0.168, +0.171] | +0.040 [+0.040, +0.041] | +0.213 [+0.211, +0.214] | 0.29 [0.29, 0.29] | 0.68 [0.68, 0.68] | 0.999 | 0.047 |
| Qwen3 596M | 28 | float32 | +0.191 [+0.189, +0.193] | +0.105 [+0.104, +0.105] | +0.220 [+0.219, +0.221] | 0.18 [0.18, 0.18] | 0.57 [0.57, 0.57] | 0.999 | 0.053 |
| Qwen3 1.7B | 28 | float32 | +0.150 [+0.150, +0.151] | +0.278 [+0.276, +0.280] | +0.208 [+0.207, +0.209] | 0.57 [0.57, 0.57] | 0.79 [0.79, 0.79] | 0.999 | 0.057 |
| Qwen3 4B | 36 | float32 | +0.257 [+0.255, +0.260] | +0.033 [+0.033, +0.034] | +0.168 [+0.167, +0.169] | 0.19 [0.19, 0.19] | 0.58 [0.58, 0.58] | 0.999 | 0.047 |
| Qwen3.5 752M | 24 | float32 | +0.058 [+0.057, +0.060] | +0.002 [+0.002, +0.003] | +0.154 [+0.153, +0.154] | 0.25 [0.25, 0.25] | 0.50 [0.50, 0.50] | 0.996 | 0.057 |
| Qwen3.5 1.9B | 24 | float32 | +0.105 [+0.104, +0.120] | +0.027 [+0.026, +0.036] | +0.167 [+0.166, +0.168] | 0.29 [0.25, 0.29] | 0.50 [0.50, 0.50] | 0.996 | 0.084 |
| Qwen3.5 4.2B | 32 | float32 | +0.173 [+0.172, +0.175] | +0.038 [+0.037, +0.039] | +0.119 [+0.119, +0.120] | 0.22 [0.22, 0.22] | 0.53 [0.53, 0.53] | 0.997 | 0.061 |
| Qwen3.5 9B | 32 | bfloat16 | +0.197 [+0.193, +0.199] | +0.053 [+0.053, +0.058] | +0.126 [+0.126, +0.129] | 0.22 [0.22, 0.22] | 0.53 [0.53, 0.56] | 0.997 | 0.070 |
| Mistral 7.2B | 32 | bfloat16 | +0.299 [+0.296, +0.300] | +0.134 [+0.134, +0.135] | +0.095 [+0.094, +0.099] | 0.19 [0.19, 0.19] | 0.72 [0.69, 0.72] | 0.999 | 0.060 |

## Relation with the model's depth L (groups with ≥ 3 distinct L)

| Group | Quantity | Models | Distinct L | Slope vs log L | 95% CI across models (t) | R² |
| --- | --- | ---: | ---: | --- | --- | --- |
| GPT-2 | median final RMS ‖x_L‖/√d | 4 | 4 | -0.16 | [-2.05, 1.72] | 0.07 |
| GPT-2 | median ‖x_L‖ / ‖x_0‖ | 4 | 4 | 0.99 | [-0.56, 2.54] | 0.79 |
| GPT-2 | median total angle Σθ_t (degrees) | 4 | 4 | 0.45 | [0.06, 0.83] | 0.92 |
| GPT-2 | median Σ‖Δx_t‖ / ‖x_L‖ | 4 | 4 | 0.36 | [0.05, 0.67] | 0.93 |
| GPT-2 | onset of the last norm regime τ2/L | 4 | 4 | 0.09 | [-0.08, 0.26] | 0.72 |
| GPT-2 | late norm growth λ3·L (per unit relative depth) | 4 | 4 | 1.11 | [-5.48, 7.71] | 0.21 |
| SmolLM2 | median final RMS ‖x_L‖/√d | 3 | 3 | -0.30 | [-12.17, 11.58] | 0.09 |
| SmolLM2 | median ‖x_L‖ / ‖x_0‖ | 3 | 3 | -2.44 | [-21.38, 16.51] | 0.73 |
| SmolLM2 | median total angle Σθ_t (degrees) | 3 | 3 | -0.25 | [-0.61, 0.11] | 0.99 |
| SmolLM2 | median Σ‖Δx_t‖ / ‖x_L‖ | 3 | 3 | 1.03 | [-2.89, 4.95] | 0.92 |
| SmolLM2 | onset of the last norm regime τ2/L | 3 | 3 | 0.17 | [-1.69, 2.03] | 0.58 |
| SmolLM2 | late norm growth λ3·L (per unit relative depth) | 3 | 3 | -2.13 | [-53.90, 49.64] | 0.21 |
| Qwen2.5 | median final RMS ‖x_L‖/√d | 4 | 3 | 2.95 | [-4.37, 10.27] | 0.60 |
| Qwen2.5 | median ‖x_L‖ / ‖x_0‖ | 4 | 3 | 1.96 | [-5.82, 9.73] | 0.37 |
| Qwen2.5 | median total angle Σθ_t (degrees) | 4 | 3 | 0.43 | [-0.44, 1.31] | 0.69 |
| Qwen2.5 | median Σ‖Δx_t‖ / ‖x_L‖ | 4 | 3 | -0.28 | [-2.30, 1.75] | 0.15 |
| Qwen2.5 | onset of the last norm regime τ2/L | 4 | 3 | 0.30 | [0.24, 0.37] | 1.00 |
| Qwen2.5 | late norm growth λ3·L (per unit relative depth) | 4 | 3 | 6.57 | [1.00, 12.14] | 0.93 |
| all models | median final RMS ‖x_L‖/√d | 20 | 7 | -0.18 | [-2.99, 2.64] | 0.00 |
| all models | median ‖x_L‖ / ‖x_0‖ | 20 | 7 | 0.81 | [-1.46, 3.08] | 0.03 |
| all models | median total angle Σθ_t (degrees) | 20 | 7 | 0.60 | [0.11, 1.09] | 0.27 |
| all models | median Σ‖Δx_t‖ / ‖x_L‖ | 20 | 7 | 0.40 | [0.03, 0.78] | 0.22 |
| all models | onset of the last norm regime τ2/L | 20 | 7 | 0.04 | [-0.18, 0.26] | 0.01 |
| all models | late norm growth λ3·L (per unit relative depth) | 20 | 7 | 0.90 | [-1.27, 3.07] | 0.04 |

## Data

- `form_comparison.csv`: every form × curve × model, with R², AICc, ΔAICc, leave-one-out and extrapolation errors, and the neighbour floor.
- `regime_fits.csv`: the selected three-regime fit for every model and curve (λ1–λ3, τ1, τ2 with bootstrap intervals).
- `curves.csv`: every curve point with its bootstrap interval.
- `depth_relation.csv`, `depth_relation_fits.csv`: per-model end-of-depth quantities, and their slopes against log L.
- `sources.csv`: the run directory used for each model.
