# Qwen/Qwen3-1.7B-Base — residual norms before normalization

Revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` · RMSNorm · L=28, d=2048 · float32 on MPS · 64 samples, 11342 tokens · 57 sites.

All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish divergence as depth tends to infinity; nothing here is extrapolated.

## Checks

- Numerical status: **valid** (nonfinite-activation site/token pairs: 0, nonfinite norms: 0).
- Hook audit: 3648 calls for 64 forwards × 57 sites (expected 3648).
- Device audit: 310 parameters and 2 buffers on MPS; loading problems: none.
- Loaded parameters: 1,720,574,976 (backbone 1,720,574,976); stage: base (pretrained, not post-trained).

## Measured findings

- Median token RMS goes from 0.033 at `pre_attn.00` to 78.1 at `pre_final` (×2.37e+03). The p05 and p95 grow by ×2.3e+03 and ×2.53e+03: growth is broad across the token distribution.
- Per-token final/initial amplification: median ×2.4e+03, p95 ×3.23e+03 (median of per-token ratios, not a ratio of medians).
- Mean growth is not monotonicity of individual tokens: 62.4% of tokens have non-decreasing RMS across all block inputs (pre-attention sites plus pre-final); the median token has 0 decrease(s).
- The median curve peaks at `pre_final` (78.1). Sites where individual tokens reach their own maximum: `pre_final` 51.0%, `pre_mlp.27` 48.5%, `pre_attn.26` 0.6%.
- Isolated maximum: RMS 359 at `pre_attn.26`, sample `wikitext2-test-03163`, position 0.
- Position contrast at the final site: median RMS 26.3 at position 0 vs 78.2 elsewhere. The largest position-0 contrast is at `pre_attn.03`: median 318 at position 0 vs 0.666 elsewhere (×477; 64 position-0 tokens).
- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: 0.157 for block 0, 6.36e+03 for block 27; largest at block 27 (6.36e+03). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes 146 → 1.06 (largest at block 0, 146). The MLP update is larger than the attention update in 28 of 28 blocks (`velocity_summary.csv`). Without the position-0 tokens the mean squared velocity goes 0.156 → 5.85e+03, largest at block 27 (5.85e+03); where the two differ, a few first-token updates dominate the all-token mean.
- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median 2.46 at block 0 (×11.7), 0.042 at block 27; largest at block 0 (2.46), smallest at block 27 (0.042). The median token's norm decreases in 0 of 28 blocks; at most 32% of tokens shrink in one block (block 27). Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the radial fraction is 84% at block 0, 0% at the last block, and a median 28% over blocks. As a ratio of sums over tokens other than position 0 (dominated by the largest moves) it peaks at 84% at block 0. Identity residual ≤ 7.9e-05. (`norm_evolution_*.csv`)
- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median 1.38 (θ ≈ 87.0°) at block 0 and 1.01 (θ ≈ 60.9°) at block 27; smallest at block 25 (0.251, θ ≈ 14.4°); after block 0, largest at block 27 (1.01) (`direction_summary.csv`).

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
