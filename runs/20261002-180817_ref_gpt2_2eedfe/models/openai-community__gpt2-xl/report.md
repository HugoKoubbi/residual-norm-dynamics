# openai-community/gpt2-xl — residual norms before normalization

Revision `15ea56dee5df4983c59b2538573817e1667135e2` · LayerNorm · L=48, d=1600 · float32 on MPS · 64 samples, 10594 tokens · 97 sites.

All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish divergence as depth tends to infinity; nothing here is extrapolated.

## Checks

- Numerical status: **valid** (nonfinite-activation site/token pairs: 0, nonfinite norms: 0).
- Hook audit: 6208 calls for 64 forwards × 97 sites (expected 6208).
- Device audit: 580 parameters and 0 buffers on MPS; loading problems: none.
- Loaded parameters: 1,557,611,200 (backbone 1,557,611,200); stage: base (pretrained, not post-trained).

## Measured findings

- Median token RMS goes from 0.0374 at `pre_attn.00` to 16.6 at `pre_final` (×444). The p05 and p95 grow by ×314 and ×861: growth is uneven across the distribution (compare the tails with the median).
- Per-token final/initial amplification: median ×487, p95 ×1.32e+03 (median of per-token ratios, not a ratio of medians).
- Mean growth is not monotonicity of individual tokens: 77.0% of tokens have non-decreasing RMS across all block inputs (pre-attention sites plus pre-final); the median token has 0 decrease(s).
- The median curve peaks at `pre_final` (16.6). Sites where individual tokens reach their own maximum: `pre_final` 72.8%, `pre_attn.47` 10.4%, `pre_mlp.47` 10.3%.
- Isolated maximum: RMS 119 at `pre_final`, sample `wikitext2-test-02614`, position 138.
- Position contrast at the final site: median RMS 5.14 at position 0 vs 16.7 elsewhere. The largest position-0 contrast is at `pre_attn.16`: median 88.4 at position 0 vs 2.75 elsewhere (×32.2; 64 position-0 tokens).
- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: 0.367 for block 0, 3.48 for block 47; largest at block 45 (16.6). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes 247 → 0.0196 (largest at block 0, 247). The MLP update is larger than the attention update in 48 of 48 blocks (`velocity_summary.csv`). Without the position-0 tokens the mean squared velocity goes 0.362 → 3.44, largest at block 45 (14.1); where the two differ, a few first-token updates dominate the all-token mean.
- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median 2.74 at block 0 (×15.5), 0.0189 at block 47; largest at block 0 (2.74), smallest at block 47 (0.0189). The median token's norm decreases in 0 of 48 blocks; at most 19% of tokens shrink in one block (block 47). Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the radial fraction is 89% at block 0, 5% at the last block, and a median 11% over blocks. As a ratio of sums over tokens other than position 0 (dominated by the largest moves) it peaks at 89% at block 0. Identity residual ≤ 8.0e-05. (`norm_evolution_*.csv`)
- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median 1.33 (θ ≈ 83.2°) at block 0 and 0.0913 (θ ≈ 5.2°) at block 47; smallest at block 47 (0.0913, θ ≈ 5.2°); after block 0, largest at block 1 (0.358) (`direction_summary.csv`).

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
