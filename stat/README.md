# Depth statistics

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
