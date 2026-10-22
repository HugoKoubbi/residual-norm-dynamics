# HuggingFaceTB/SmolLM2-135M — residual norms before normalization

Revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` · RMSNorm · L=30, d=576 · float32 on MPS · 64 samples, 11476 tokens · 61 sites.

All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish divergence as depth tends to infinity; nothing here is extrapolated.

## Checks

- Numerical status: **valid** (nonfinite-activation site/token pairs: 0, nonfinite norms: 0).
- Hook audit: 3904 calls for 64 forwards × 61 sites (expected 3904).
- Device audit: 272 parameters and 2 buffers on MPS; loading problems: none.
- Loaded parameters: 134,515,008 (backbone 134,515,008); stage: base (pretrained, not post-trained).

## Measured findings

- Median token RMS goes from 0.111 at `pre_attn.00` to 37.8 at `pre_final` (×341). The p05 and p95 grow by ×318 and ×345: growth is broad across the token distribution.
- Per-token final/initial amplification: median ×343, p95 ×468 (median of per-token ratios, not a ratio of medians).
- Mean growth is not monotonicity of individual tokens: 5.2% of tokens have non-decreasing RMS across all block inputs (pre-attention sites plus pre-final); the median token has 2 decrease(s).
- The median curve peaks at `pre_final` (37.8). Sites where individual tokens reach their own maximum: `pre_final` 90.4%, `pre_mlp.29` 8.9%, `pre_attn.12` 0.6%.
- Isolated maximum: RMS 844 at `pre_attn.12`, sample `wikitext2-test-03651`, position 0.
- Position contrast at the final site: median RMS 16.8 at position 0 vs 37.9 elsewhere. The largest position-0 contrast is at `pre_attn.12`: median 807 at position 0 vs 5.61 elsewhere (×144; 64 position-0 tokens).
- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: 3.95 for block 0, 800 for block 29; largest at block 11 (3.67e+03). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes 343 → 0.724 (largest at block 0, 343). The MLP update is larger than the attention update in 27 of 30 blocks (`velocity_summary.csv`). Without the position-0 tokens the mean squared velocity goes 3.95 → 668, largest at block 29 (668); where the two differ, a few first-token updates dominate the all-token mean.
- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median 2.78 at block 0 (×16.2), 0.185 at block 29; largest at block 0 (2.78), smallest at block 11 (-0.00807). The median token's norm decreases in 1 of 30 blocks; at most 57% of tokens shrink in one block (block 11). Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the radial fraction is 88% at block 0, 7% at the last block, and a median 9% over blocks. As a ratio of sums over tokens other than position 0 (dominated by the largest moves) it peaks at 90% at block 2. Identity residual ≤ 9.2e-05. (`norm_evolution_*.csv`)
- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median 1.4 (θ ≈ 88.9°) at block 0 and 0.675 (θ ≈ 39.4°) at block 29; smallest at block 14 (0.203, θ ≈ 11.7°); after block 0, largest at block 29 (0.675) (`direction_summary.csv`).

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
