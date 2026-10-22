# HuggingFaceTB/SmolLM3-3B-Base — residual norms before normalization

Revision `d78a42f79198603e614095753484a04c10c2b940` · RMSNorm · L=36, d=2048 · float32 on MPS · 64 samples, 10933 tokens · 73 sites.

All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish divergence as depth tends to infinity; nothing here is extrapolated.

## Checks

- Numerical status: **valid** (nonfinite-activation site/token pairs: 0, nonfinite norms: 0).
- Hook audit: 4672 calls for 64 forwards × 73 sites (expected 4672).
- Device audit: 326 parameters and 2 buffers on MPS; loading problems: none.
- Loaded parameters: 3,075,098,624 (backbone 3,075,098,624); stage: base (pretrained, not post-trained).

## Measured findings

- Median token RMS goes from 0.117 at `pre_attn.00` to 1.13 at `pre_final` (×9.72). The p05 and p95 grow by ×7.66 and ×7.97: growth is broad across the token distribution.
- Per-token final/initial amplification: median ×9.6, p95 ×14.2 (median of per-token ratios, not a ratio of medians).
- Mean growth is not monotonicity of individual tokens: 0.0% of tokens have non-decreasing RMS across all block inputs (pre-attention sites plus pre-final); the median token has 6 decrease(s).
- The median curve peaks at `pre_final` (1.13). Sites where individual tokens reach their own maximum: `pre_final` 99.4%, `pre_mlp.21` 0.6%, `pre_attn.00` 0.0%.
- Isolated maximum: RMS 15.5 at `pre_mlp.21`, sample `wikitext2-test-00098`, position 0.
- Position contrast at the final site: median RMS 0.945 at position 0 vs 1.13 elsewhere. The largest position-0 contrast is at `pre_attn.03`: median 14.8 at position 0 vs 0.0868 elsewhere (×170; 64 position-0 tokens).
- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: 0.0146 for block 0, 0.649 for block 35; largest at block 1 (1.27). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes 0.975 → 1.57 (largest at block 1, 74.9). The MLP update is larger than the attention update in 34 of 36 blocks (`velocity_summary.csv`). Without the position-0 tokens the mean squared velocity goes 0.0146 → 0.647, largest at block 35 (0.647); where the two differ, a few first-token updates dominate the all-token mean.
- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median -0.254 at block 0 (×0.776), 0.497 at block 35; largest at block 35 (0.497), smallest at block 0 (-0.254). The median token's norm decreases in 4 of 36 blocks; at most 77% of tokens shrink in one block (block 0). Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the radial fraction is 6% at block 0, 34% at the last block, and a median 2% over blocks. As a ratio of sums over tokens other than position 0 (dominated by the largest moves) it peaks at 41% at block 35. Identity residual ≤ 2.6e-05. (`norm_evolution_*.csv`)
- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median 1.07 (θ ≈ 64.7°) at block 0 and 0.701 (θ ≈ 41.0°) at block 35; smallest at block 32 (0.265, θ ≈ 15.2°); after block 0, largest at block 35 (0.701) (`direction_summary.csv`).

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
- RMSNorm does not remove the coordinate mean (LayerNorm does). The normalization type does not change the definition of the incoming raw norm measured here.
- A large residual norm does not by itself imply numerical instability, worse language modelling, or separation between token directions.

Statistics: `summary.csv` (groups: all_nonpad, non_special), `position_summary.csv`. Quantiles: linear interpolation between order statistics (NumPy 'linear', Hyndman-Fan type 7), float32.
