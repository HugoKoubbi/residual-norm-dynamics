# mistralai/Mistral-7B-v0.3 — residual norms before normalization

Revision `caa1feb0e54d415e2df31207e5f4e273e33509b1` · RMSNorm · L=32, d=4096 · bfloat16 on MPS · 64 samples, 12288 tokens · 65 sites.

All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish divergence as depth tends to infinity; nothing here is extrapolated.

## Checks

- Numerical status: **valid** (nonfinite-activation site/token pairs: 0, nonfinite norms: 0).
- Hook audit: 4160 calls for 64 forwards × 65 sites (expected 4160).
- Device audit: 291 parameters and 2 buffers on MPS; loading problems: none.
- Loaded parameters: 7,248,023,552 (backbone 7,113,805,824); stage: base (pretrained, not post-trained).

## Measured findings

- Median token RMS goes from 0.00221 at `pre_attn.00` to 0.545 at `pre_final` (×247). The p05 and p95 grow by ×323 and ×257: growth is broad across the token distribution.
- Per-token final/initial amplification: median ×259, p95 ×446 (median of per-token ratios, not a ratio of medians).
- Mean growth is not monotonicity of individual tokens: 83.5% of tokens have non-decreasing RMS across all block inputs (pre-attention sites plus pre-final); the median token has 0 decrease(s).
- The median curve peaks at `pre_final` (0.545). Sites where individual tokens reach their own maximum: `pre_final` 53.8%, `pre_mlp.31` 45.2%, `pre_mlp.28` 0.4%.
- Isolated maximum: RMS 5.2 at `pre_mlp.28`, sample `wikitext2-test-00047`, position 4.
- Position contrast at the final site: median RMS 0.454 at position 0 vs 0.546 elsewhere. The largest position-0 contrast is at `pre_attn.02`: median 0.268 at position 0 vs 0.0064 elsewhere (×41.9; 64 position-0 tokens).
- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: 0.000141 for block 0, 0.146 for block 31; largest at block 31 (0.146). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes 56.4 → 0.434 (largest at block 0, 56.4). The MLP update is larger than the attention update in 32 of 32 blocks (`velocity_summary.csv`). Without the position-0 tokens the mean squared velocity goes 0.000141 → 0.146, largest at block 31 (0.146); where the two differ, a few first-token updates dominate the all-token mean.
- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median 0.738 at block 0 (×2.09), 0.0974 at block 31; largest at block 0 (0.738), smallest at block 26 (0.0745). The median token's norm decreases in 0 of 32 blocks; at most 15% of tokens shrink in one block (block 31). Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the radial fraction is 42% at block 0, 4% at the last block, and a median 9% over blocks. As a ratio of sums over tokens other than position 0 (dominated by the largest moves) it peaks at 94% at block 1. Identity residual ≤ 2.4e-05. (`norm_evolution_*.csv`)
- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median 0.887 (θ ≈ 52.7°) at block 0 and 0.524 (θ ≈ 30.4°) at block 31; smallest at block 27 (0.279, θ ≈ 16.1°); after block 0, largest at block 1 (0.656) (`direction_summary.csv`).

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
