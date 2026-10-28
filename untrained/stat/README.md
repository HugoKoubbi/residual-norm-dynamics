# Token norms along depth: trained and untrained

The figures of [`stat/`](../../stat/README.md), drawn again by the same code for the 13 architectures that were also measured with random weights ([`untrained/`](../README.md) explains how they were built). Each pair shows **the trained checkpoints first, then the same architectures untrained**. The two figures of a pair share their axis ranges, so heights can be compared directly. The trained figures are those of `stat/` without the 7 larger models that were not run untrained (Qwen2.5-3B, Qwen3-4B-Base, Qwen3.5-4B-Base, SmolLM3-3B-Base, Qwen2.5-7B, Qwen3.5-9B-Base, Mistral-7B-v0.3); `stat/` explains every figure in more detail.

> ### What changes without training
>
> 1. **The three phases are learned; untrained norms grow like a random walk.** From block 2 to L−1 the median norm grows ×3.9–137.2 in the trained checkpoints and ×2.50–6.08 untrained. Fitted with the three phases, the untrained growth slows down from phase to phase in 13 of 13 architectures (median +18%, +6%, +3% per layer). After training the end phase is faster than the middle in 12 of 13 (median +11%, +5%, +20%).
> 2. **At initialisation the updates have a fixed size and are orthogonal to the residual.** The mean squared update ‖Δx‖²/d changes by ×0.99–2.28 from block 2 to L−1 (trained ×3–7838), and the median cos(x, Δx) stays within ±0.05 at every block (trained: 0.16–0.53 in the last third). Then ‖x_t‖² grows linearly in t: a random walk.
> 3. **Some regularities of `stat/` hold without training.** Three straight segments fit the untrained log-norm as well (R² 0.997–0.999) because its curvature is smooth. The curves of different depths collapse in relative depth at least as well (held-out R² 1.000 against 0.983). The end-phase rate λ3 scales like 1/L in both (slope against L -0.91 [-1.01, -0.54] untrained, -0.71 [-1.22, -0.50] trained), as it does for a random walk, whose growth rate at block t is about 1/(2t). What only training produces is a slow middle followed by a faster end, from about 0.68 L, with blocks that write along the residual.

## 1. Overview: growth since block 2 and the three phases

**Trained:**

![overview, trained](figures/trained/overview.png)

**Untrained:**

![overview, untrained](figures/untrained/overview.png)

**How to read it.**

- Left: the median token norm at each block, divided by its value at block 2, against the relative depth t/L; one line per model (colour = family). Shaded: the three phases of the fit at the median breakpoints; the text gives the median growth per layer in each phase.
- Right: the growth per layer in each phase (e^λ − 1), one dot per model; grey lines join a model's three phases; black bars: medians.

**What we see.**

- **Total growth:** ×3.9–137.2 trained, ×2.50–6.08 untrained, on the same vertical axis.
- **Order of the phases.** Untrained: every architecture slows down from phase to phase (13 of 13; median +18%, +6%, +3% per layer). Trained: the middle is the slowest phase in 10 of 13 and the end is faster than the middle in 12 of 13 (median +11%, +5%, +20%).

## 2. The three-phase fit of the median norm

**Trained:**

![fit_norm, trained](figures/trained/fit_norm.png)

**Untrained:**

![fit_norm, untrained](figures/untrained/fit_norm.png)

**How to read it.**

- One panel per family. Dots: the median norm at each block (log scale); line: the three-phase fit; vertical ticks: its breakpoints τ1, τ2. Legend: growth rate λ per block in each phase and R².
- Filled dots are the blocks used by the fit (2 ≤ t ≤ L−1); hollow dots are left out.

**What we see.**

- **The fit is as close without training:** R² 0.997–0.999 untrained, 0.996–0.999 trained. Three straight segments on a log scale can follow a smooth bend, so a high R² alone does not show three phases; the order of the rates does (section 1), and so does the comparison of forms (next).

## 3. Which functional form fits best

**Trained:**

![form_comparison, trained](figures/trained/form_comparison.png)

**Untrained:**

![form_comparison, untrained](figures/untrained/form_comparison.png)

**How to read it.**

- Fifteen candidate forms (rows), fitted to every model's curve; one panel per curve. Dot: median over the models of the error when each layer is left out and predicted; bar: interquartile range. Right: median R² and the number of models for which the form has the best AICc. Dashed: the error of predicting a layer from its two neighbours. Bold: the three exponential phases.

**What we see.**

- **Median norm.** The three phases have the best AICc in 6 of 13 trained models and in 0 of 13 untrained, where the best forms are cubic in log t (6), 3 power-law regimes (2 breaks in log t) (5), 2 power-law regimes (break in log t) (2).
- **The other curves.** The three phases are best for the squared velocity, direction change and relative step in 6, 7 and 6 trained models, against 0, 0 and 0 untrained.

## 4. The local growth rate of the norm

**Trained:**

![local_rate_norm, trained](figures/trained/local_rate_norm.png)

**Untrained:**

![local_rate_norm, untrained](figures/untrained/local_rate_norm.png)

**How to read it.**

- d log‖x_t‖/dt, the growth rate per block (centred difference), against t/L; band: 95% bootstrap interval. A phase of constant exponential growth is a flat stretch.

**What we see.**

- **Untrained: falling all along depth.** The mean rate over the last third is below that of the middle third in 13 of 13 architectures, as for a random walk.
- **Trained: rising again at the end.** The last third grows faster than the middle third in 13 of 13.

## 5. The three phases of every model, in relative depth

**Trained:**

![regimes, trained](figures/trained/regimes.png)

**Untrained:**

![regimes, untrained](figures/untrained/regimes.png)

**How to read it.**

- One row per model; its fitted range is split at the breakpoints τ1, τ2. Colour: growth rate per unit of relative depth λ·L (red: growing, blue: shrinking); numbers: the rate per block λ. One column per curve.

**What we see.**

- **Earlier breakpoints untrained:** τ1/L 0.18, τ2/L 0.43 in median, against 0.25 and 0.68 trained.
- **Norm column.** Untrained the rate falls from segment to segment in 13 of 13 rows; trained the last segment is the fastest of the three in 9 of 13.

## 6. The size of the updates: mean ‖x_t − x_(t−1)‖² / d

**Trained:**

![fit_velocity, trained](figures/trained/fit_velocity.png)

**Untrained:**

![fit_velocity, untrained](figures/untrained/fit_velocity.png)

**How to read it.**

- Same layout as the norm fit, for the mean squared update per coordinate.

**What we see.**

- **Untrained: nearly flat.** From block 2 to L−1 it changes by ×0.99–2.28 (median ×1.21). In a pre-norm block the input of each sublayer is normalised, so with random weights the update has about the same size at every depth.
- **Trained: growing** ×3–7838 (median ×47).

## 7. Direction change per block: median ‖x̂_t − x̂_(t−1)‖

**Trained:**

![fit_direction, trained](figures/trained/fit_direction.png)

**Untrained:**

![fit_direction, untrained](figures/untrained/fit_direction.png)

**How to read it.**

- Same layout, for the change of direction of the unit vector x̂ = x/‖x‖ in one block.

**What we see.**

- **Untrained: steadily smaller with depth,** ×0.19–0.41 from block 2 to L−1: each update of fixed size turns a longer vector less.
- **Trained:** ×0.34–1.55; it grows again in 2 of 13.

## 8. Relative step per block: median ‖Δx‖ / ‖x‖

**Trained:**

![fit_relstep, trained](figures/trained/fit_relstep.png)

**Untrained:**

![fit_relstep, untrained](figures/untrained/fit_relstep.png)

**How to read it.**

- Same layout, for the size of the update relative to the vector it is added to.

**What we see.**

- **Untrained: close to a power law,** with a slope of -0.69 to -0.57 against t on log-log axes (updates of fixed size on a norm with ‖x_t‖² ∝ t would give −0.5).
- **Trained:** slopes -0.32 to 0.38.

## 9. Alignment of each update with the residual: median cos(x_(t−1), Δx_t)

**Trained:**

![alignment, trained](figures/trained/alignment.png)

**Untrained:**

![alignment, untrained](figures/untrained/alignment.png)

**How to read it.**

- One panel per family; band: 95% bootstrap interval. > 0: the update lengthens the residual; ≈ 0: orthogonal (random-walk-like); < 0: it shortens it.

**What we see.**

- **Untrained: zero.** The median over depth is -0.002 to +0.006 per architecture, and no block goes beyond ±0.05.
- **Trained: positive, larger at the end:** 0.16–0.53 in median over the last third. Training makes the blocks write along the residual, which is what makes the norm grow faster than a random walk.

## 10. Do all models follow one curve in relative depth?

**Trained:**

![universality, trained](figures/trained/universality.png)

**Untrained:**

![universality, untrained](figures/untrained/universality.png)

**How to read it.**

- One column per curve. Each model's curve (blocks 2 to L−1) is shifted and stretched to best match a shared curve G (thick line). Top: depth rescaled to t/L; bottom: aligned by absolute layer t.
- Panel titles: median held-out R² when G is rebuilt without each model and used to predict it.

**What we see.**

- **Untrained curves collapse at least as well:** held-out R² 1.000 for the norm (trained 0.983), 1.000 for the direction change (0.595) and 0.999 for the relative step (0.240). All random walks have the same shape, so a shared curve is not by itself a sign of training.
- **The alignment has nothing to share untrained** (held-out R² 0.045, trained 0.672): it is noise around 0.

## 11. Relative depth or absolute layer, model by model

**Trained:**

![universality_scores, trained](figures/trained/universality_scores.png)

**Untrained:**

![universality_scores, untrained](figures/untrained/universality_scores.png)

**How to read it.**

- One pair of dots per model: held-out R² when the models are aligned by absolute layer (grey) and by relative depth (blue), joined by a line; bars: medians. Above: the number of models predicted better in relative depth, and a two-sided sign test.

**What we see.**

- **Norm.** Predicted better in relative depth for 10 of 13 trained models (sign test p = 0.092) and 7 of 13 untrained (sign test p = 1): at initialisation the two alignments do equally well.
- **Alignment.** 12 of 13 trained (sign test p = 0.0034); 5 of 13 untrained (sign test p = 0.58).

## 12. Accumulated direction change and relative step

**Trained:**

![universality_alt, trained](figures/trained/universality_alt.png)

**Untrained:**

![universality_alt, untrained](figures/untrained/universality_alt.png)

**How to read it.**

- Columns 1 and 3: the per-layer direction change and relative step. The others accumulate them per token from block 2: total angle Σθ, Σ‖Δx‖/‖x‖, and the path length divided by the current norm. Same layout as the universality figure; 'beyond the simplest trend' is the share of what the simplest trend misses that the shared curve explains.

**What we see.**

- **Untrained, every curve is almost exactly shared** (held-out R² 1.000 for the accumulated ones). Beyond the simplest trend: 0.82 for the total angle untrained, -0.40 trained.

## 13. Accumulated quantities: relative depth or absolute layer

**Trained:**

![universality_alt_scores, trained](figures/trained/universality_alt_scores.png)

**Untrained:**

![universality_alt_scores, untrained](figures/untrained/universality_alt_scores.png)

**How to read it.**

- Same layout as the scores above, for the five quantities of the previous figure.

**What we see.**

- **Untrained, the accumulated quantities follow the absolute layer.** Predicted better in relative depth for the total angle in 1 of 13 (sign test p = 0.0034), for Σ relative step in 1 of 13 (sign test p = 0.0034) and for path / norm in 1 of 13 (sign test p = 0.0034): what accumulates in a random walk depends on the number of blocks applied, not on the fraction of the network.
- **Trained:** 10 of 13 (sign test p = 0.092), 7 of 13 (sign test p = 1) and 9 of 13 (sign test p = 0.27).

## 14. The same curves in plain units

**Trained:**

![universality_readable, trained](figures/trained/universality_readable.png)

**Untrained:**

![universality_readable, untrained](figures/untrained/universality_readable.png)

**How to read it.**

- Nothing is fitted: the measured median over tokens in the units on the axis, on blocks 2 to L−1. Top: relative depth; bottom: absolute layer. Thin lines: models (colour = family); thick line and band: median and middle half of the models.
- Norm: share of the log-growth from block 2 to L−1 already done; squared speed: relative to the model's own geometric mean; angle: the median turn per block; direction of the update: cos(x, Δx).

**What we see.**

- **Half-way through the network** (t = L/2) the untrained norm has done 64–80% of its log-growth; the trained one 16–50%.
- **Angle per block.** Untrained it falls from 46° at block 2 to 12° at block L−1 (medians); trained from 28° to 17°.

## 15. Accumulated rotation and change in plain units

**Trained:**

![universality_alt_readable, trained](figures/trained/universality_alt_readable.png)

**Untrained:**

![universality_alt_readable, untrained](figures/untrained/universality_alt_readable.png)

**How to read it.**

- Same layout as the previous figure, for quantities accumulated from block 2. Shares divide a model's curve by its own value at block L−1.

**What we see.**

- **The total turn is similar:** from block 2 to L−1 the median token turns by 270–682° untrained and 158–576° trained (medians 481° and 471°).
- **Path length / final norm:** 3.06–6.74 untrained, 1.48–3.46 trained.

## 16. Within each family: one shared shape (norm)

**Trained:**

![family_fits_norm, trained](figures/trained/family_fits_norm.png)

**Untrained:**

![family_fits_norm, untrained](figures/untrained/family_fits_norm.png)

**How to read it.**

- One panel per family with at least two sizes. Dots: the median norm; lines: one three-phase shape shared by the family in relative depth, each size adding its level and amplitude; dashed lines: the breakpoints. Legend: held-out R² of each size predicted from the others.

**What we see.**

- **Untrained:** held-out R² 0.989–0.999 over sizes; trained 0.924–0.996.
- **Breakpoints at fixed fractions of depth** are the best description in 5 of 5 families untrained and 4 of 5 trained.

## 17. Within each family: one shared shape (squared velocity)

**Trained:**

![family_fits_velocity, trained](figures/trained/family_fits_velocity.png)

**Untrained:**

![family_fits_velocity, untrained](figures/untrained/family_fits_velocity.png)

**How to read it.**

- Same layout, for the mean squared update.

**What we see.**

- **Untrained there is little shape to share:** the curves are nearly flat (section 6), and R², which compares the error with a curve's own variation, is low: held-out R² 0.08–0.87 per family (median over sizes), against 0.84–0.99 trained.

## 18. Within each family: fixed fractions of depth or fixed layers?

**Trained:**

![family_variants, trained](figures/trained/family_variants.png)

**Untrained:**

![family_variants, untrained](figures/untrained/family_variants.png)

**How to read it.**

- Rows: families; columns: the four ways of placing the two breakpoints (each at a fixed fraction of the depth or at a fixed layer). Each cell: ΔAICc to the best way (0 = best) and the held-out R². Left: the norm; right: the squared velocity.

**What we see.**

- **Norm, best way per family.** Untrained: both at fixed fractions of depth in 5 of 5 families. Trained: both at fixed fractions of depth in 4 of 5 families (SmolLM2: τ1 at a fixed layer, τ2 at a fixed fraction).

## 19. Within each family: total growth against depth

**Trained:**

![family_amplitude, trained](figures/trained/family_amplitude.png)

**Untrained:**

![family_amplitude, untrained](figures/untrained/family_amplitude.png)

**How to read it.**

- Amplitude c_m of each size (its total log-growth per unit of relative depth, in its family's shared shape) against the number of layers L, log-log. Title: the common within-family slope with its 95% interval: 0 = the same growth per unit of relative depth, 1 = the same growth per layer.

**What we see.**

- **Slope** +0.20 [-0.18, +0.58] trained, +0.03 [-0.03, +0.20] untrained: in neither case does a deeper size grow in proportion to its number of layers.

## 20. Which phase parameters are fixed in relative depth?

**Trained:**

![parameter_scaling, trained](figures/trained/parameter_scaling.png)

**Untrained:**

![parameter_scaling, untrained](figures/untrained/parameter_scaling.png)

**How to read it.**

- One dot per model: each three-phase parameter of the median norm against L (log-log). Black: least-squares slope with a bootstrap interval. Dotted: slope 0 (the same number of layers, or the same rate per layer, in every model); dashed: slope +1 for breakpoints, −1 for rates (the same in relative depth).

**What we see.**

- **Start of the end phase τ2:** slope +1.16 [+0.84, +1.89] trained, consistent with a fixed fraction of the depth (+1); +0.73 [+0.40, +0.92] untrained.
- **End-phase rate λ3 ∝ 1/L in both:** -0.71 [-1.22, -0.50] trained, -0.91 [-1.01, -0.54] untrained. For a random walk the growth rate at block t is about 1/(2t), so at a fixed fraction of the depth it scales like 1/L: this regularity of `stat/` does not need training.
- **End of the start phase τ1:** -0.40 [-1.54, +0.42] trained, +0.38 [+0.21, +0.64] untrained.

## 21. End-of-depth quantities against the depth L

**Trained:**

![depth_relation, trained](figures/trained/depth_relation.png)

**Untrained:**

![depth_relation, untrained](figures/untrained/depth_relation.png)

**How to read it.**

- One dot per model; per-family and all-model fits against L on log-log axes (slope with 95% interval in the legend): final RMS, amplification ‖x_L‖/‖x_0‖, total angle turned, path length / final norm, and two parameters of the end phase (τ2/L, λ3·L).

**What we see.**

- **Untrained: the √L of a random walk.** Over all models the total angle grows with slope +0.56 [+0.48, +0.64] and the path length / final norm with +0.49 [+0.48, +0.50]. Both are 0.5 for a random walk: L steps of fixed size end at a distance ∝ √L, and the angles, ∝ 1/√t, add up to ∝ √L.
- **Trained:** +0.38 [-0.21, +0.98] and +0.31 [-0.20, +0.82].

## Reproduction

`prenorm-untrained-pages` (all five pages; `--pages` for some). It reads the per-token arrays of the trained runs and of `configs/untrained.yaml`, reruns each page's analysis on both and draws each figure twice with that page's own code.
