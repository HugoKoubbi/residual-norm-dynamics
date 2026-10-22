# Depth statistics

How each per-layer curve relates to depth, for the 20 checkpoints measured on the Mac. Produced by `prenorm-stat` from the saved per-token arrays; no model is re-run. The method is in the docstring of [`src/prenorm_probe/stat.py`](../src/prenorm_probe/stat.py).

- **Fits.** Power law `y ∝ t^k` by OLS on (log t, log y). `t` is the number of blocks applied. Fit range `2 ≤ t ≤ L−1`, which excludes the embedding, the first block's jump and the last block. An exponential fit is reported for comparison.
- **Uncertainty.** 95% bootstrap intervals over the 64 texts (B = 400, seed 0). They are narrow because token norms are concentrated and there are about 11k tokens per model. The limiting uncertainty is the shape of the curve: most log-log R² are below 0.9. Exponents fitted separately on the first and second halves of the depth show the curvature.
- **Tokens.** Position-0 tokens are excluded everywhere.
- **Interpretation.** These are descriptive summaries of finite checkpoints, not limits as L → ∞. Across models, width, data and training change together with L.

## Figures

### Every fitted exponent, with intervals

![Every fitted exponent, with intervals](figures/exponents_forest.png)

[PDF](figures/exponents_forest.pdf)

### Token norm along depth, with power-law fits (α)

![Token norm along depth, with power-law fits (α)](figures/fit_norm.png)

[PDF](figures/fit_norm.pdf)

### Mean squared velocity (β)

![Mean squared velocity (β)](figures/fit_velocity.png)

[PDF](figures/fit_velocity.pdf)

### Direction change per block (γ)

![Direction change per block (γ)](figures/fit_direction.png)

[PDF](figures/fit_direction.pdf)

### Relative step size ‖Δx‖/‖x‖ (δ)

![Relative step size ‖Δx‖/‖x‖ (δ)](figures/fit_relstep.png)

[PDF](figures/fit_relstep.pdf)

### Random walk or aligned updates? (α_rms vs β)

![Random walk or aligned updates? (α_rms vs β)](figures/alpha_vs_beta.png)

[PDF](figures/alpha_vs_beta.pdf)

### Alignment of each update with the residual

![Alignment of each update with the residual](figures/alignment.png)

[PDF](figures/alignment.pdf)

### Local growth exponent of the norm

![Local growth exponent of the norm](figures/local_slope_norm.png)

[PDF](figures/local_slope_norm.pdf)

### Power law or exponential?

![Power law or exponential?](figures/powerlaw_vs_exponential.png)

[PDF](figures/powerlaw_vs_exponential.pdf)

### End-of-depth quantities against the model's depth L

![End-of-depth quantities against the model's depth L](figures/depth_relation.png)

[PDF](figures/depth_relation.pdf)

## Exponents per model (fit on 2 ≤ t ≤ L−1, 95% bootstrap intervals; R² of the log-log fit)

| Model | L | dtype | α norm | α: 1st half → 2nd half | norm, exponential: λ per block (R²) | β velocity | γ direction | δ rel. step | α_rms |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-2 124M | 12 | float32 | 0.69 [0.69, 0.69] (R² 0.78) | 0.29 → 1.98 | 0.138 (R² 0.92) | 1.87 [1.86, 1.89] (R² 0.72) | 0.20 [0.19, 0.21] (R² 0.63) | 0.38 [0.38, 0.39] (R² 0.54) | 0.68 [0.67, 0.68] (R² 0.77) |
| GPT-2 355M | 24 | float32 | 0.56 [0.56, 0.57] (R² 0.69) | 0.25 → 2.09 | 0.067 (R² 0.88) | 1.45 [1.43, 1.46] (R² 0.57) | 0.13 [0.12, 0.14] (R² 0.43) | 0.24 [0.23, 0.24] (R² 0.31) | 0.55 [0.54, 0.55] (R² 0.68) |
| GPT-2 774M | 36 | float32 | 0.75 [0.74, 0.76] (R² 0.85) | 0.45 → 1.95 | 0.060 (R² 0.98) | 1.07 [1.06, 1.09] (R² 0.55) | -0.18 [-0.19, -0.18] (R² 0.59) | -0.25 [-0.25, -0.24] (R² 0.35) | 0.73 [0.72, 0.74] (R² 0.85) |
| GPT-2 1.6B | 48 | float32 | 0.84 [0.82, 0.85] (R² 0.88) | 0.52 → 1.97 | 0.052 (R² 0.99) | 1.42 [1.39, 1.45] (R² 0.65) | -0.19 [-0.20, -0.18] (R² 0.67) | -0.27 [-0.27, -0.26] (R² 0.48) | 0.95 [0.93, 0.97] (R² 0.81) |
| SmolLM2 135M | 30 | float32 | 0.86 [0.86, 0.86] (R² 0.79) | 0.45 → 2.69 | 0.082 (R² 0.95) | 1.37 [1.35, 1.38] (R² 0.45) | -0.01 [-0.02, -0.01] (R² 0.00) | -0.03 [-0.03, -0.02] (R² 0.00) | 0.73 [0.71, 0.74] (R² 0.71) |
| SmolLM2 362M | 32 | float32 | 0.91 [0.91, 0.92] (R² 0.77) | 0.50 → 3.05 | 0.083 (R² 0.94) | 1.52 [1.50, 1.54] (R² 0.54) | -0.06 [-0.07, -0.05] (R² 0.14) | -0.05 [-0.06, -0.05] (R² 0.03) | 0.84 [0.82, 0.85] (R² 0.75) |
| SmolLM2 1.7B | 24 | float32 | 1.38 [1.38, 1.39] (R² 0.87) | 0.96 → 3.70 | 0.152 (R² 0.96) | 1.43 [1.41, 1.46] (R² 0.29) | -0.21 [-0.22, -0.20] (R² 0.62) | -0.32 [-0.32, -0.31] (R² 0.47) | 0.47 [0.44, 0.51] (R² 0.24) |
| SmolLM3 3.1B | 36 | float32 | 0.70 [0.69, 0.70] (R² 0.76) | 0.31 → 2.26 | 0.058 (R² 0.95) | 0.85 [0.84, 0.86] (R² 0.58) | -0.25 [-0.26, -0.25] (R² 0.54) | -0.22 [-0.22, -0.22] (R² 0.46) | 0.69 [0.68, 0.70] (R² 0.76) |
| Qwen2.5 494M | 24 | float32 | 0.80 [0.79, 0.80] (R² 0.74) | 0.40 → 2.86 | 0.093 (R² 0.90) | 1.18 [1.17, 1.18] (R² 0.50) | -0.22 [-0.23, -0.21] (R² 0.68) | -0.22 [-0.22, -0.21] (R² 0.40) | 0.79 [0.79, 0.79] (R² 0.73) |
| Qwen2.5 1.5B | 28 | float32 | 0.74 [0.74, 0.75] (R² 0.70) | 0.40 → 2.90 | 0.076 (R² 0.87) | 1.05 [1.04, 1.07] (R² 0.44) | -0.23 [-0.24, -0.22] (R² 0.70) | -0.19 [-0.20, -0.18] (R² 0.40) | 0.73 [0.72, 0.73] (R² 0.69) |
| Qwen2.5 3.1B | 36 | float32 | 0.83 [0.83, 0.83] (R² 0.75) | 0.54 → 2.91 | 0.068 (R² 0.89) | 1.32 [1.23, 1.63] (R² 0.43) | -0.05 [-0.05, -0.04] (R² 0.05) | -0.01 [-0.01, 0.00] (R² 0.00) | 0.70 [0.61, 0.87] (R² 0.65) |
| Qwen2.5 7.6B | 28 | bfloat16 | 1.05 [1.04, 1.06] (R² 0.81) | 0.71 → 3.31 | 0.104 (R² 0.92) | 1.08 [1.03, 1.16] (R² 0.17) | -0.07 [-0.08, -0.06] (R² 0.17) | -0.08 [-0.08, -0.07] (R² 0.11) | 0.88 [0.85, 0.91] (R² 0.53) |
| Qwen3 596M | 28 | float32 | 1.55 [1.55, 1.55] (R² 0.81) | 0.80 → 4.49 | 0.157 (R² 0.97) | 2.76 [2.76, 2.77] (R² 0.76) | -0.22 [-0.23, -0.21] (R² 0.53) | -0.16 [-0.16, -0.15] (R² 0.24) | 1.54 [1.54, 1.54] (R² 0.81) |
| Qwen3 1.7B | 28 | float32 | 1.94 [1.94, 1.95] (R² 0.83) | 0.99 → 5.16 | 0.195 (R² 0.98) | 3.60 [3.59, 3.60] (R² 0.79) | -0.17 [-0.18, -0.16] (R² 0.48) | -0.12 [-0.12, -0.11] (R² 0.15) | 1.93 [1.92, 1.93] (R² 0.83) |
| Qwen3 4B | 36 | float32 | 1.26 [1.25, 1.27] (R² 0.80) | 0.75 → 4.17 | 0.101 (R² 0.93) | 2.05 [2.02, 2.07] (R² 0.67) | -0.14 [-0.15, -0.13] (R² 0.34) | -0.14 [-0.15, -0.13] (R² 0.30) | 1.29 [1.20, 1.35] (R² 0.87) |
| Qwen3.5 752M | 24 | float32 | 0.73 [0.73, 0.74] (R² 0.66) | 0.15 → 2.72 | 0.089 (R² 0.88) | 1.04 [1.03, 1.04] (R² 0.45) | -0.22 [-0.23, -0.22] (R² 0.66) | -0.19 [-0.20, -0.19] (R² 0.45) | 0.73 [0.72, 0.73] (R² 0.66) |
| Qwen3.5 1.9B | 24 | float32 | 0.98 [0.98, 0.99] (R² 0.78) | 0.40 → 2.94 | 0.114 (R² 0.95) | 1.62 [1.61, 1.63] (R² 0.66) | -0.16 [-0.17, -0.16] (R² 0.52) | -0.16 [-0.16, -0.15] (R² 0.33) | 0.98 [0.97, 0.98] (R² 0.78) |
| Qwen3.5 4.2B | 32 | float32 | 1.01 [1.00, 1.01] (R² 0.85) | 0.60 → 2.78 | 0.089 (R² 0.97) | 1.69 [1.68, 1.70] (R² 0.77) | -0.15 [-0.16, -0.14] (R² 0.43) | -0.19 [-0.20, -0.18] (R² 0.48) | 1.00 [1.00, 1.01] (R² 0.85) |
| Qwen3.5 9B | 32 | bfloat16 | 1.15 [1.15, 1.16] (R² 0.87) | 0.74 → 3.01 | 0.101 (R² 0.97) | 2.33 [2.32, 2.35] (R² 0.82) | 0.12 [0.12, 0.13] (R² 0.27) | -0.00 [-0.01, 0.00] (R² 0.00) | 1.14 [1.14, 1.15] (R² 0.88) |
| Mistral 7.2B | 32 | bfloat16 | 1.63 [1.63, 1.64] (R² 0.96) | 1.21 → 2.60 | 0.136 (R² 0.98) | 1.58 [1.56, 1.59] (R² 0.32) | -0.32 [-0.32, -0.31] (R² 0.80) | -0.39 [-0.40, -0.38] (R² 0.85) | 0.13 [0.11, 0.14] (R² 0.51) |

## Summary of the fits

- **Norm, exponential vs power law.** For 20 of 20 models, the exponential fit (log ‖x_t‖ linear in t) describes the median norm better than the power law: R² 0.87–0.99, against 0.66–0.96 in log-log.
- **Curvature.** For 20 of 20 models, the power-law exponent is larger on the second half of the depth than on the first: the growth steepens with depth (see `local_slope_norm`).
- **Caveat.** These describe each checkpoint over its own layers only. They are not evidence of divergence or explosion as L → ∞.

## Relation with the model's depth L (log-log, groups with ≥ 3 distinct L)

| Group | Quantity | Models | Distinct L | Slope vs log L | 95% CI across models (t) | 95% CI, text bootstrap only | R² |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| GPT-2 | median final RMS ‖x_L‖/√d | 4 | 4 | -0.16 | [-2.05, 1.72] | [-0.18, -0.15] | 0.07 |
| GPT-2 | median ‖x_L‖ / ‖x_0‖ | 4 | 4 | 0.99 | [-0.56, 2.54] | [0.97, 1.01] | 0.79 |
| GPT-2 | median total angle Σθ_t (degrees) | 4 | 4 | 0.45 | [0.06, 0.83] | [0.44, 0.45] | 0.92 |
| GPT-2 | median Σ‖Δx_t‖ / ‖x_L‖ | 4 | 4 | 0.36 | [0.05, 0.67] | [0.35, 0.37] | 0.93 |
| GPT-2 | α (norm exponent within the model) | 4 | 4 | 0.11 | [-0.37, 0.58] | [0.10, 0.12] | 0.32 |
| SmolLM2 | median final RMS ‖x_L‖/√d | 3 | 3 | -0.30 | [-12.17, 11.58] | [-0.31, -0.28] | 0.09 |
| SmolLM2 | median ‖x_L‖ / ‖x_0‖ | 3 | 3 | -2.44 | [-21.38, 16.51] | [-2.46, -2.41] | 0.73 |
| SmolLM2 | median total angle Σθ_t (degrees) | 3 | 3 | -0.25 | [-0.61, 0.11] | [-0.26, -0.24] | 0.99 |
| SmolLM2 | median Σ‖Δx_t‖ / ‖x_L‖ | 3 | 3 | 1.03 | [-2.89, 4.95] | [1.01, 1.05] | 0.92 |
| SmolLM2 | α (norm exponent within the model) | 3 | 3 | -1.82 | [-9.24, 5.60] | [-1.83, -1.81] | 0.91 |
| Qwen2.5 | median final RMS ‖x_L‖/√d | 4 | 3 | 2.95 | [-4.37, 10.27] | [2.93, 2.97] | 0.60 |
| Qwen2.5 | median ‖x_L‖ / ‖x_0‖ | 4 | 3 | 1.96 | [-5.82, 9.73] | [1.93, 1.98] | 0.37 |
| Qwen2.5 | median total angle Σθ_t (degrees) | 4 | 3 | 0.43 | [-0.44, 1.31] | [0.42, 0.44] | 0.69 |
| Qwen2.5 | median Σ‖Δx_t‖ / ‖x_L‖ | 4 | 3 | -0.28 | [-2.30, 1.75] | [-0.30, -0.25] | 0.15 |
| Qwen2.5 | α (norm exponent within the model) | 4 | 3 | 0.04 | [-2.41, 2.48] | [0.03, 0.04] | 0.00 |
| all models | median final RMS ‖x_L‖/√d | 20 | 7 | -0.18 | [-2.99, 2.64] | [-0.18, -0.16] | 0.00 |
| all models | median ‖x_L‖ / ‖x_0‖ | 20 | 7 | 0.81 | [-1.46, 3.08] | [0.80, 0.82] | 0.03 |
| all models | median total angle Σθ_t (degrees) | 20 | 7 | 0.60 | [0.11, 1.09] | [0.60, 0.61] | 0.27 |
| all models | median Σ‖Δx_t‖ / ‖x_L‖ | 20 | 7 | 0.40 | [0.03, 0.78] | [0.40, 0.41] | 0.22 |
| all models | α (norm exponent within the model) | 20 | 7 | 0.15 | [-0.50, 0.80] | [0.14, 0.15] | 0.01 |

## Data

- `fits_by_model.csv`: every fit, with its exponent, interval, R², and exponential rate.
- `curves.csv`: every curve point with its bootstrap interval.
- `depth_relation.csv`: per-model end-of-depth quantities.
- `depth_relation_fits.csv`: slopes against log L.
- `sources.csv`: the run directory used for each model.
