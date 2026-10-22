# HuggingFaceTB/SmolLM2-1.7B — residual norms before normalization

Revision `effd688a12921b4cc83e3312b6feb579f70f9c71` · RMSNorm · L=24, d=2048 · float32 on MPS · 64 samples, 11476 tokens · 49 sites.

All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish divergence as depth tends to infinity; nothing here is extrapolated.

## Checks

- Numerical status: **valid** (nonfinite-activation site/token pairs: 0, nonfinite norms: 0).
- Hook audit: 3136 calls for 64 forwards × 49 sites (expected 3136).
- Device audit: 218 parameters and 2 buffers on MPS; loading problems: none.
- Loaded parameters: 1,711,376,384 (backbone 1,711,376,384); stage: base (pretrained, not post-trained).

## Measured findings

- Median token RMS goes from 0.0612 at `pre_attn.00` to 48.9 at `pre_final` (×799). The p05 and p95 grow by ×672 and ×805: growth is broad across the token distribution.
- Per-token final/initial amplification: median ×800, p95 ×1.09e+03 (median of per-token ratios, not a ratio of medians).
- Mean growth is not monotonicity of individual tokens: 58.6% of tokens have non-decreasing RMS across all block inputs (pre-attention sites plus pre-final); the median token has 0 decrease(s).
- The median curve peaks at `pre_final` (48.9). Sites where individual tokens reach their own maximum: `pre_final` 95.5%, `pre_mlp.23` 2.9%, `pre_attn.08` 0.6%.
- Isolated maximum: RMS 606 at `pre_attn.08`, sample `wikitext2-test-02267`, position 0.
- Position contrast at the final site: median RMS 17.3 at position 0 vs 48.9 elsewhere. The largest position-0 contrast is at `pre_attn.08`: median 564 at position 0 vs 3 elsewhere (×188; 64 position-0 tokens).
- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: 0.239 for block 0, 2.34e+03 for block 23; largest at block 23 (2.34e+03). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes 67.8 → 1.89 (largest at block 0, 67.8). The MLP update is larger than the attention update in 24 of 24 blocks (`velocity_summary.csv`). Without the position-0 tokens the mean squared velocity goes 0.216 → 1.73e+03, largest at block 23 (1.73e+03); where the two differ, a few first-token updates dominate the all-token mean.
- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median 1.77 at block 0 (×5.9), 0.464 at block 23; largest at block 0 (1.77), smallest at block 9 (0.0372). The median token's norm decreases in 0 of 24 blocks; at most 19% of tokens shrink in one block (block 9). Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the radial fraction is 70% at block 0, 19% at the last block, and a median 22% over blocks. As a ratio of sums over tokens other than position 0 (dominated by the largest moves) it peaks at 96% at block 1. Identity residual ≤ 6.8e-05. (`norm_evolution_*.csv`)
- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median 1.32 (θ ≈ 82.7°) at block 0 and 0.949 (θ ≈ 56.6°) at block 23; smallest at block 21 (0.277, θ ≈ 15.9°); after block 0, largest at block 23 (0.949) (`direction_summary.csv`).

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
