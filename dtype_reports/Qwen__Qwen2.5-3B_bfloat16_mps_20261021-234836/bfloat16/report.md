# Qwen/Qwen2.5-3B — residual norms before normalization

Revision `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b` · RMSNorm · L=36, d=2048 · bfloat16 on MPS · 64 samples, 11342 tokens · 73 sites.

All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish divergence as depth tends to infinity; nothing here is extrapolated.

## Checks

- Numerical status: **valid** (nonfinite-activation site/token pairs: 0, nonfinite norms: 0).
- Hook audit: 4672 calls for 64 forwards × 73 sites (expected 4672).
- Device audit: 434 parameters and 2 buffers on MPS; loading problems: none.
- Loaded parameters: 3,085,938,688 (backbone 3,085,938,688); stage: base (pretrained, not post-trained).

## Measured findings

- Median token RMS goes from 0.0231 at `pre_attn.00` to 10.4 at `pre_final` (×448). The p05 and p95 grow by ×463 and ×495: growth is broad across the token distribution.
- Per-token final/initial amplification: median ×463, p95 ×633 (median of per-token ratios, not a ratio of medians).
- Mean growth is not monotonicity of individual tokens: 0.5% of tokens have non-decreasing RMS across all block inputs (pre-attention sites plus pre-final); the median token has 4 decrease(s).
- The median curve peaks at `pre_mlp.35` (10.5). Sites where individual tokens reach their own maximum: `pre_mlp.35` 55.4%, `pre_final` 42.4%, `pre_attn.35` 1.1%.
- Isolated maximum: RMS 97.2 at `pre_attn.21`, sample `wikitext2-test-02370`, position 0.
- Position contrast at the final site: median RMS 12 at position 0 vs 10.4 elsewhere. The largest position-0 contrast is at `pre_attn.04`: median 75.7 at position 0 vs 0.626 elsewhere (×121; 64 position-0 tokens).
- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: 0.211 for block 0, 48.9 for block 35; largest at block 30 (52.4). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes 412 → 0.39 (largest at block 0, 412). The MLP update is larger than the attention update in 36 of 36 blocks (`velocity_summary.csv`). Without the position-0 tokens the mean squared velocity goes 0.21 → 48, largest at block 35 (48); where the two differ, a few first-token updates dominate the all-token mean.
- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median 2.99 at block 0 (×19.9), 0.0501 at block 35; largest at block 0 (2.99), smallest at block 22 (0.00866). The median token's norm decreases in 0 of 36 blocks; at most 40% of tokens shrink in one block (block 22). Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the radial fraction is 90% at block 0, 2% at the last block, and a median 4% over blocks. As a ratio of sums over tokens other than position 0 (dominated by the largest moves) it peaks at 95% at block 2. Identity residual ≤ 1.6e-05. (`norm_evolution_*.csv`)
- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median 1.38 (θ ≈ 87.0°) at block 0 and 0.525 (θ ≈ 30.4°) at block 35; smallest at block 2 (0.267, θ ≈ 15.4°); after block 0, largest at block 35 (0.525) (`direction_summary.csv`).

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
