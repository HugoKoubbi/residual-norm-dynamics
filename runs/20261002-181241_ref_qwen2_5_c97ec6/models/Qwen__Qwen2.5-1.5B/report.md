# Qwen/Qwen2.5-1.5B — residual norms before normalization

Revision `8faed761d45a263340a0528343f099c05c9a4323` · RMSNorm · L=28, d=1536 · float32 on MPS · 64 samples, 11342 tokens · 57 sites.

All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish divergence as depth tends to infinity; nothing here is extrapolated.

## Checks

- Numerical status: **valid** (nonfinite-activation site/token pairs: 0, nonfinite norms: 0).
- Hook audit: 3648 calls for 64 forwards × 57 sites (expected 3648).
- Device audit: 338 parameters and 2 buffers on MPS; loading problems: none.
- Loaded parameters: 1,543,714,304 (backbone 1,543,714,304); stage: base (pretrained, not post-trained).

## Measured findings

- Median token RMS goes from 0.0246 at `pre_attn.00` to 7.78 at `pre_final` (×316). The p05 and p95 grow by ×328 and ×353: growth is broad across the token distribution.
- Per-token final/initial amplification: median ×326, p95 ×442 (median of per-token ratios, not a ratio of medians).
- Mean growth is not monotonicity of individual tokens: 0.4% of tokens have non-decreasing RMS across all block inputs (pre-attention sites plus pre-final); the median token has 4 decrease(s).
- The median curve peaks at `pre_mlp.27` (8.19). Sites where individual tokens reach their own maximum: `pre_mlp.27` 69.1%, `pre_final` 29.2%, `pre_attn.27` 1.2%.
- Isolated maximum: RMS 307 at `pre_attn.11`, sample `wikitext2-test-00047`, position 0.
- Position contrast at the final site: median RMS 20 at position 0 vs 7.78 elsewhere. The largest position-0 contrast is at `pre_attn.03`: median 278 at position 0 vs 0.773 elsewhere (×359; 64 position-0 tokens).
- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: 0.244 for block 0, 33 for block 27; largest at block 26 (466). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes 419 → 0.618 (largest at block 0, 419). The MLP update is larger than the attention update in 28 of 28 blocks (`velocity_summary.csv`). Without the position-0 tokens the mean squared velocity goes 0.242 → 30.2, largest at block 27 (30.2); where the two differ, a few first-token updates dominate the all-token mean.
- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median 3 at block 0 (×20), 0.0498 at block 27; largest at block 0 (3), smallest at block 14 (-0.0102). The median token's norm decreases in 1 of 28 blocks; at most 62% of tokens shrink in one block (block 14). Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the radial fraction is 90% at block 0, 1% at the last block, and a median 5% over blocks. As a ratio of sums over tokens other than position 0 (dominated by the largest moves) it peaks at 90% at block 0. Identity residual ≤ 2.9e-05. (`norm_evolution_*.csv`)
- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median 1.38 (θ ≈ 87.4°) at block 0 and 0.691 (θ ≈ 40.4°) at block 27; smallest at block 26 (0.269, θ ≈ 15.5°); after block 0, largest at block 27 (0.691) (`direction_summary.csv`).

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
