# openai-community/gpt2 — residual norms before normalization

Revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` · LayerNorm · L=12, d=768 · float32 on MPS · 2 samples, 54 tokens · 25 sites.

All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish divergence as depth tends to infinity; nothing here is extrapolated.

## Checks

- Numerical status: **valid** (nonfinite-activation site/token pairs: 0, nonfinite norms: 0).
- Hook audit: 50 calls for 2 forwards × 25 sites (expected 50).
- Device audit: 148 parameters and 0 buffers on MPS; loading problems: none.
- Loaded parameters: 124,439,808 (backbone 124,439,808); stage: base (pretrained, not post-trained).

## Measured findings

- Median token RMS goes from 0.179 at `pre_attn.00` to 16.1 at `pre_final` (×90.2). The p05 and p95 grow by ×76.8 and ×82.3: growth is broad across the token distribution.
- Per-token final/initial amplification: median ×90.1, p95 ×110 (median of per-token ratios, not a ratio of medians).
- Mean growth is not monotonicity of individual tokens: 79.6% of tokens have non-decreasing RMS across all block inputs (pre-attention sites plus pre-final); the median token has 0 decrease(s).
- The median curve peaks at `pre_final` (16.1). Sites where individual tokens reach their own maximum: `pre_final` 96.3%, `pre_attn.11` 3.7%, `pre_attn.00` 0.0%.
- Isolated maximum: RMS 114 at `pre_attn.11`, sample `smoke-002`, position 0.
- Position contrast at the final site: median RMS 13.9 at position 0 vs 16.2 elsewhere. The largest position-0 contrast is at `pre_attn.03`: median 92.8 at position 0 vs 2.24 elsewhere (×41.4; 2 position-0 tokens).
- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: 4.69 for block 0, 478 for block 11; largest at block 11 (478). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes 122 → 1.61 (largest at block 0, 122). The MLP update is larger than the attention update in 11 of 12 blocks (`velocity_summary.csv`). Without the position-0 tokens the mean squared velocity goes 4 → 114, largest at block 11 (114); where the two differ, a few first-token updates dominate the all-token mean.
- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median 2.41 at block 0 (×11.1), 0.631 at block 11; largest at block 0 (2.41), smallest at block 1 (0.0467). The median token's norm decreases in 0 of 12 blocks; at most 13% of tokens shrink in one block (block 1). Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the radial fraction is 85% at block 0, 51% at the last block, and a median 22% over blocks. As a ratio of sums over tokens other than position 0 (dominated by the largest moves) it peaks at 85% at block 0. Identity residual ≤ 1.3e-05. (`norm_evolution_*.csv`)
- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median 1.29 (θ ≈ 80.1°) at block 0 and 0.632 (θ ≈ 36.8°) at block 11; smallest at block 4 (0.21, θ ≈ 12.0°); after block 0, largest at block 11 (0.632) (`direction_summary.csv`).

## Figures

- [rms_vs_depth](figures/rms_vs_depth.png) ([pdf](figures/rms_vs_depth.pdf)) — mean and median token RMS per block, pre-attention/pre-mixer and pre-MLP series, pre-final at L; p05–p95 token band
- [l2_vs_depth](figures/l2_vs_depth.png) ([pdf](figures/l2_vs_depth.pdf)) — the same for raw L2 norms (log scale)
- [amplification](figures/amplification.png) ([pdf](figures/amplification.pdf)) — median and p95 per-token amplification relative to the token's first block input
- [position_heatmap](figures/position_heatmap.png) ([pdf](figures/position_heatmap.pdf)) — mean RMS by depth and token position, with the number of contributing samples
- [trajectories](figures/trajectories.png) ([pdf](figures/trajectories.pdf)) — individual token RMS trajectories for a fixed seeded subset plus first/last positions
- [velocity](figures/velocity.png) ([pdf](figures/velocity.pdf)) — mean squared finite-difference velocity ||x_{l+1} - x_l||^2 / d per block, with the mixer and MLP update components, and the same relative to ||x_l||^2
- [norm_evolution](figures/norm_evolution.png) ([pdf](figures/norm_evolution.pdf)) — each token's norm ||x_l|| across block inputs (per-layer distribution, position 0 apart), its per-block log growth, and the radial vs angular split of the squared velocity
- [direction](figures/direction.png) ([pdf](figures/direction.pdf)) — change of each token's unit direction ||x_{l+1}/||x_{l+1}|| - x_l/||x_l|| || per block: quantiles, update components, and the per-layer distribution

## Caveats

- The p05–p95 bands are token distributions, not confidence intervals.
- Token positions from different tokenizers are not matched tokens; cross-model plots compare RMS at relative depth only. Width, training data, tokenizer and architecture all differ between models.
- LayerNorm removes the coordinate mean before rescaling (RMSNorm does not). The normalization type does not change the definition of the incoming raw norm measured here.
- A large residual norm does not by itself imply numerical instability, worse language modelling, or separation between token directions.

Statistics: `summary.csv` (groups: all_nonpad, non_special), `position_summary.csv`. Quantiles: linear interpolation between order statistics (NumPy 'linear', Hyndman-Fan type 7), float32.
