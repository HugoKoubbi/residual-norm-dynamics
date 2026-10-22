# Qwen/Qwen3.5-2B-Base — residual norms before normalization

Revision `b1485b2fa6dfa1287294f269f5fb618e03d52d7c` · RMSNorm (1 + weight) · L=24, d=2048 · float32 on MPS · 64 samples, 11240 tokens · 49 sites.


First site of each block is **pre_mixer** (Gated DeltaNet `linear_attention` or `full_attention`); block types: full_attention, linear_attention.
All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish divergence as depth tends to infinity; nothing here is extrapolated.

## Checks

- Numerical status: **valid** (nonfinite-activation site/token pairs: 0, nonfinite norms: 0).
- Hook audit: 3136 calls for 64 forwards × 49 sites (expected 3136).
- Device audit: 320 parameters and 2 buffers on MPS; loading problems: none.
- Loaded parameters: 1,881,825,088 (backbone 1,881,825,088); stage: base (pretrained, not post-trained).

## Measured findings

- Median token RMS goes from 0.0148 at `pre_mixer.00` to 0.984 at `pre_final` (×66.5). The p05 and p95 grow by ×57.5 and ×61.5: growth is broad across the token distribution.
- Per-token final/initial amplification: median ×65.6, p95 ×83 (median of per-token ratios, not a ratio of medians).
- Mean growth is not monotonicity of individual tokens: 3.3% of tokens have non-decreasing RMS across all block inputs (pre-mixer sites plus pre-final); the median token has 2 decrease(s).
- The median curve peaks at `pre_final` (0.984). Sites where individual tokens reach their own maximum: `pre_final` 99.4%, `pre_mixer.15` 0.4%, `pre_mixer.23` 0.2%.
- Isolated maximum: RMS 1.54 at `pre_final`, sample `wikitext2-test-03023`, position 83.
- Position contrast at the final site: median RMS 0.769 at position 0 vs 0.984 elsewhere. The largest position-0 contrast is at `pre_mixer.15`: median 0.944 at position 0 vs 0.226 elsewhere (×4.19; 64 position-0 tokens).
- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: 0.00267 for block 0, 0.533 for block 23; largest at block 23 (0.533). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes 12.3 → 0.948 (largest at block 0, 12.3). The MLP update is larger than the mixer update in 23 of 24 blocks (`velocity_summary.csv`). Without the position-0 tokens the mean squared velocity goes 0.00266 → 0.533, largest at block 23 (0.533); where the two differ, a few first-token updates dominate the all-token mean.
- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median 1.19 at block 0 (×3.3), 0.259 at block 23; largest at block 0 (1.19), smallest at block 7 (-0.028). The median token's norm decreases in 2 of 24 blocks; at most 75% of tokens shrink in one block (block 7). Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the radial fraction is 48% at block 0, 10% at the last block, and a median 9% over blocks. As a ratio of sums over tokens other than position 0 (dominated by the largest moves) it peaks at 49% at block 0. Identity residual ≤ 5.7e-07. (`norm_evolution_*.csv`)
- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median 1.33 (θ ≈ 83.4°) at block 0 and 0.782 (θ ≈ 46.0°) at block 23; smallest at block 21 (0.338, θ ≈ 19.4°); after block 0, largest at block 23 (0.782) (`direction_summary.csv`).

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
