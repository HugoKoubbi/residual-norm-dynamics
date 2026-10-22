# openai-community/gpt2-large — residual norms before normalization

Revision `32b71b12589c2f8d625668d2335a01cac3249519` · LayerNorm · L=36, d=1280 · float32 on MPS · 64 samples, 10594 tokens · 73 sites.

All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish divergence as depth tends to infinity; nothing here is extrapolated.

## Checks

- Numerical status: **valid** (nonfinite-activation site/token pairs: 0, nonfinite norms: 0).
- Hook audit: 4672 calls for 64 forwards × 73 sites (expected 4672).
- Device audit: 436 parameters and 0 buffers on MPS; loading problems: none.
- Loaded parameters: 774,030,080 (backbone 774,030,080); stage: base (pretrained, not post-trained).

## Measured findings

- Median token RMS goes from 0.0513 at `pre_attn.00` to 11.2 at `pre_final` (×218). The p05 and p95 grow by ×180 and ×197: growth is broad across the token distribution.
- Per-token final/initial amplification: median ×222, p95 ×314 (median of per-token ratios, not a ratio of medians).
- Mean growth is not monotonicity of individual tokens: 85.6% of tokens have non-decreasing RMS across all block inputs (pre-attention sites plus pre-final); the median token has 0 decrease(s).
- The median curve peaks at `pre_final` (11.2). Sites where individual tokens reach their own maximum: `pre_final` 79.4%, `pre_mlp.35` 11.5%, `pre_attn.35` 4.4%.
- Isolated maximum: RMS 77 at `pre_attn.22`, sample `wikitext2-test-00141`, position 0.
- Position contrast at the final site: median RMS 4.34 at position 0 vs 11.2 elsewhere. The largest position-0 contrast is at `pre_attn.14`: median 67.1 at position 0 vs 2.34 elsewhere (×28.7; 64 position-0 tokens).
- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: 0.341 for block 0, 5.3 for block 35; largest at block 33 (7.75). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes 114 → 0.0569 (largest at block 0, 114). The MLP update is larger than the attention update in 35 of 36 blocks (`velocity_summary.csv`). Without the position-0 tokens the mean squared velocity goes 0.332 → 5.26, largest at block 34 (5.3); where the two differ, a few first-token updates dominate the all-token mean.
- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median 2.36 at block 0 (×10.6), 0.0281 at block 35; largest at block 0 (2.36), smallest at block 35 (0.0281). The median token's norm decreases in 0 of 36 blocks; at most 10% of tokens shrink in one block (block 35). Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the radial fraction is 84% at block 0, 2% at the last block, and a median 9% over blocks. As a ratio of sums over tokens other than position 0 (dominated by the largest moves) it peaks at 86% at block 0. Identity residual ≤ 4.1e-05. (`norm_evolution_*.csv`)
- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median 1.26 (θ ≈ 78.1°) at block 0 and 0.199 (θ ≈ 11.4°) at block 35; smallest at block 34 (0.144, θ ≈ 8.2°); after block 0, largest at block 1 (0.425) (`direction_summary.csv`).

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
