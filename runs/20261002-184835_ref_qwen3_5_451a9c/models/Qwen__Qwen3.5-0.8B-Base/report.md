# Qwen/Qwen3.5-0.8B-Base — residual norms before normalization

Revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` · RMSNorm (1 + weight) · L=24, d=1024 · float32 on MPS · 64 samples, 11240 tokens · 49 sites.


First site of each block is **pre_mixer** (Gated DeltaNet `linear_attention` or `full_attention`); block types: full_attention, linear_attention.
All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish divergence as depth tends to infinity; nothing here is extrapolated.

## Checks

- Numerical status: **valid** (nonfinite-activation site/token pairs: 0, nonfinite norms: 0).
- Hook audit: 3136 calls for 64 forwards × 49 sites (expected 3136).
- Device audit: 320 parameters and 2 buffers on MPS; loading problems: none.
- Loaded parameters: 752,393,024 (backbone 752,393,024); stage: base (pretrained, not post-trained).

## Measured findings

- Median token RMS goes from 0.0203 at `pre_mixer.00` to 0.415 at `pre_final` (×20.4). The p05 and p95 grow by ×17.8 and ×19.3: growth is broad across the token distribution.
- Per-token final/initial amplification: median ×20.4, p95 ×25.6 (median of per-token ratios, not a ratio of medians).
- Mean growth is not monotonicity of individual tokens: 0.0% of tokens have non-decreasing RMS across all block inputs (pre-mixer sites plus pre-final); the median token has 3 decrease(s).
- The median curve peaks at `pre_final` (0.415). Sites where individual tokens reach their own maximum: `pre_final` 96.6%, `pre_mixer.23` 2.8%, `pre_mixer.15` 0.6%.
- Isolated maximum: RMS 0.674 at `pre_final`, sample `wikitext2-test-00475`, position 43.
- Position contrast at the final site: median RMS 0.315 at position 0 vs 0.415 elsewhere. The largest position-0 contrast is at `pre_mixer.07`: median 0.391 at position 0 vs 0.0692 elsewhere (×5.65; 64 position-0 tokens).
- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: 0.00191 for block 0, 0.101 for block 23; largest at block 23 (0.101). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes 4.77 → 0.933 (largest at block 0, 4.77). The MLP update is larger than the mixer update in 21 of 24 blocks (`velocity_summary.csv`). Without the position-0 tokens the mean squared velocity goes 0.0019 → 0.102, largest at block 23 (0.102); where the two differ, a few first-token updates dominate the all-token mean.
- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median 0.661 at block 0 (×1.94), 0.225 at block 23; largest at block 0 (0.661), smallest at block 7 (-0.0585). The median token's norm decreases in 3 of 24 blocks; at most 87% of tokens shrink in one block (block 7). Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the radial fraction is 20% at block 0, 7% at the last block, and a median 6% over blocks. As a ratio of sums over tokens other than position 0 (dominated by the largest moves) it peaks at 24% at block 0. Identity residual ≤ 3.4e-07. (`norm_evolution_*.csv`)
- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median 1.32 (θ ≈ 82.5°) at block 0 and 0.809 (θ ≈ 47.7°) at block 23; smallest at block 21 (0.32, θ ≈ 18.4°); after block 0, largest at block 23 (0.809) (`direction_summary.csv`).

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
