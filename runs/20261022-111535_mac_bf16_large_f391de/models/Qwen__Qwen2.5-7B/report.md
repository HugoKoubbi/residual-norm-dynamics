# Qwen/Qwen2.5-7B — residual norms before normalization

Revision `d149729398750b98c0af14eb82c78cfe92750796` · RMSNorm · L=28, d=3584 · bfloat16 on MPS · 64 samples, 11342 tokens · 57 sites.

All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish divergence as depth tends to infinity; nothing here is extrapolated.

## Checks

- Numerical status: **valid** (nonfinite-activation site/token pairs: 0, nonfinite norms: 0).
- Hook audit: 3648 calls for 64 forwards × 57 sites (expected 3648).
- Device audit: 339 parameters and 2 buffers on MPS; loading problems: none.
- Loaded parameters: 7,615,616,512 (backbone 7,070,619,136); stage: base (pretrained, not post-trained).

## Measured findings

- Median token RMS goes from 0.0158 at `pre_attn.00` to 10.1 at `pre_final` (×641). The p05 and p95 grow by ×567 and ×880: growth is uneven across the distribution (compare the tails with the median).
- Per-token final/initial amplification: median ×651, p95 ×1.03e+03 (median of per-token ratios, not a ratio of medians).
- Mean growth is not monotonicity of individual tokens: 13.4% of tokens have non-decreasing RMS across all block inputs (pre-attention sites plus pre-final); the median token has 2 decrease(s).
- The median curve peaks at `pre_mlp.27` (10.2). Sites where individual tokens reach their own maximum: `pre_mlp.27` 50.6%, `pre_final` 48.5%, `pre_mlp.16` 0.5%.
- Isolated maximum: RMS 272 at `pre_mlp.14`, sample `wikitext2-test-02443`, position 0.
- Position contrast at the final site: median RMS 37.5 at position 0 vs 10.1 elsewhere. The largest position-0 contrast is at `pre_attn.05`: median 222 at position 0 vs 0.508 elsewhere (×437; 64 position-0 tokens).
- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: 0.0484 for block 0, 103 for block 27; largest at block 3 (182). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes 205 → 1.45 (largest at block 3, 345). The MLP update is larger than the attention update in 28 of 28 blocks (`velocity_summary.csv`). Without the position-0 tokens the mean squared velocity goes 0.0468 → 78.6, largest at block 27 (78.6); where the two differ, a few first-token updates dominate the all-token mean.
- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median 2.63 at block 0 (×13.9), 0.327 at block 27; largest at block 0 (2.63), smallest at block 12 (0.0215). The median token's norm decreases in 0 of 28 blocks; at most 33% of tokens shrink in one block (block 9). Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the radial fraction is 88% at block 0, 12% at the last block, and a median 10% over blocks. As a ratio of sums over tokens other than position 0 (dominated by the largest moves) it peaks at 99% at block 3. Identity residual ≤ 3.8e-05. (`norm_evolution_*.csv`)
- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median 1.3 (θ ≈ 80.8°) at block 0 and 0.873 (θ ≈ 51.8°) at block 27; smallest at block 16 (0.324, θ ≈ 18.6°); after block 0, largest at block 27 (0.873) (`direction_summary.csv`).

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
