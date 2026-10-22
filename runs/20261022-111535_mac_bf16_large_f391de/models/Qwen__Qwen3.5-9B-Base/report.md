# Qwen/Qwen3.5-9B-Base — residual norms before normalization

Revision `68c46c4b3498877f3ef123c856ecfde50c39f404` · RMSNorm (1 + weight) · L=32, d=4096 · bfloat16 on MPS · 64 samples, 11240 tokens · 65 sites.


First site of each block is **pre_mixer** (Gated DeltaNet `linear_attention` or `full_attention`); block types: full_attention, linear_attention.
All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish divergence as depth tends to infinity; nothing here is extrapolated.

## Checks

- Numerical status: **valid** (nonfinite-activation site/token pairs: 0, nonfinite norms: 0).
- Hook audit: 4160 calls for 64 forwards × 65 sites (expected 4160).
- Device audit: 427 parameters and 2 buffers on MPS; loading problems: none.
- Loaded parameters: 8,953,803,264 (backbone 7,936,684,544); stage: base (pretrained, not post-trained).

## Measured findings

- Median token RMS goes from 0.0134 at `pre_mixer.00` to 4.39 at `pre_final` (×329). The p05 and p95 grow by ×324 and ×377: growth is broad across the token distribution.
- Per-token final/initial amplification: median ×336, p95 ×522 (median of per-token ratios, not a ratio of medians).
- Mean growth is not monotonicity of individual tokens: 6.8% of tokens have non-decreasing RMS across all block inputs (pre-mixer sites plus pre-final); the median token has 2 decrease(s).
- The median curve peaks at `pre_final` (4.39). Sites where individual tokens reach their own maximum: `pre_final` 99.3%, `pre_mlp.31` 0.5%, `pre_mixer.27` 0.2%.
- Isolated maximum: RMS 9.13 at `pre_final`, sample `wikitext2-test-02700`, position 111.
- Position contrast at the final site: median RMS 3.88 at position 0 vs 4.39 elsewhere. The largest position-0 contrast is at `pre_mixer.07`: median 1.01 at position 0 vs 0.342 elsewhere (×2.95; 64 position-0 tokens).
- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: 0.0123 for block 0, 9.07 for block 31; largest at block 31 (9.07). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes 71 → 0.806 (largest at block 0, 71). The MLP update is larger than the mixer update in 29 of 32 blocks (`velocity_summary.csv`). Without the position-0 tokens the mean squared velocity goes 0.0122 → 9.05, largest at block 31 (9.05); where the two differ, a few first-token updates dominate the all-token mean.
- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median 2.13 at block 0 (×8.42), 0.262 at block 31; largest at block 0 (2.13), smallest at block 2 (-0.0329). The median token's norm decreases in 1 of 32 blocks; at most 71% of tokens shrink in one block (block 2). Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the radial fraction is 79% at block 0, 12% at the last block, and a median 11% over blocks. As a ratio of sums over tokens other than position 0 (dominated by the largest moves) it peaks at 80% at block 0. Identity residual ≤ 7.9e-07. (`norm_evolution_*.csv`)
- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median 1.3 (θ ≈ 81.4°) at block 0 and 0.695 (θ ≈ 40.7°) at block 31; smallest at block 1 (0.196, θ ≈ 11.2°); after block 0, largest at block 31 (0.695) (`direction_summary.csv`).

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
