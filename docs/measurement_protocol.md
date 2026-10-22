# Measurement protocol

This document fixes the definitions the code implements. The motivation is in
`PRENORM_HOOKS_EXPLAINED.md`, and the specification is in `PRENORM_EXPERIMENT_AGENT_BRIEF.md`.

## 1. Residual computation and sites

For block `ℓ = 0 … L−1` of a sequential pre-normalized transformer:

```
u_ℓ     = x_ℓ + Mixer_ℓ( N_ℓ,1(x_ℓ) )
x_{ℓ+1} = u_ℓ + MLP_ℓ(  N_ℓ,2(u_ℓ) )
```

| Site id | Tensor | `layer` | Hooked module (input side) |
| --- | --- | --- | --- |
| `pre_attn.ℓ` (`pre_mixer.ℓ` for Qwen3.5) | `x_ℓ` | ℓ | block's first norm |
| `pre_mlp.ℓ` | `u_ℓ` | ℓ | block's second norm |
| `pre_final` | `x_L` | L | final norm |

This gives `2L+1` sites, ordered as they execute:
`pre_attn.00, pre_mlp.00, pre_attn.01, …, pre_mlp.{L−1}, pre_final`.

### Module mapping (paths relative to the loaded wrapper)

| Family (wrapper) | First norm | Second norm | Final norm | Backbone called |
| --- | --- | --- | --- | --- |
| GPT-2 (`GPT2LMHeadModel`) | `transformer.h.ℓ.ln_1` | `transformer.h.ℓ.ln_2` | `transformer.ln_f` | `transformer` |
| SmolLM2 / Llama (`LlamaForCausalLM`) | `model.layers.ℓ.input_layernorm` | `model.layers.ℓ.post_attention_layernorm` | `model.norm` | `model` |
| Qwen2.5 (`Qwen2ForCausalLM`) | same | same | same | `model` |
| Qwen3 (`Qwen3ForCausalLM`) | same | same | same | `model` |
| SmolLM3 (`SmolLM3ForCausalLM`) | same | same | same | `model` |
| Qwen3.5 (`Qwen3_5ForCausalLM`, text-only route) | same | same | same | `model` (`Qwen3_5TextModel`) |

`post_attention_layernorm` is a **pre-MLP** norm. Its name does not make these blocks
post-LN. The sequential structure was confirmed in the installed Transformers 5.17.0 source
for every family.

**Excluded norms:**
- Qwen3 and Qwen3.5 `self_attn.q_norm` / `self_attn.k_norm`, which act on head features.
- Qwen3.5 `linear_attn.norm`, the gated RMSNorm inside DeltaNet.

The adapter asserts that none of these is selected. `sites.json` lists every excluded module.

### Qwen3.5 specifics

- Blocks follow `config.layer_types`, a mix of `linear_attention` (Gated DeltaNet) and
  `full_attention`. The first site is labelled `pre_mixer`, and every site records `block_type`.
- `Qwen3_5RMSNorm` computes `x / rms(x) * (1 + weight)`. The recorded scale parameterization
  is therefore `gamma = 1 + weight`, and `effective_gain_mean` uses `1 + weight`.
- **Text-only loading route:** `Qwen3_5ForCausalLM` from the multimodal checkpoint. The vision
  tower and MTP head are declared ignorable by the class. `prenorm-check-model` loads the
  official `Qwen3_5ForConditionalGeneration` wrapper and asserts two things: every text
  parameter is bit-equal, and the backbone's `last_hidden_state` equals the wrapper's text
  path.
- The accelerated packages `fla`, `causal_conv1d` and `kernels` must be absent, so the
  PyTorch reference implementations run on MPS: `torch_chunk_gated_delta_rule`, which uses
  `torch.linalg.solve_triangular`, and `F.conv1d` depthwise convolution. The Transformers log
  lines confirming the reference path are stored in the compatibility report.

## 2. Hooks

- `register_forward_pre_hook(..., with_kwargs=True)` on each site module. The hook reads
  `args[0]`, or `hidden_states` / `input` / `x` from the keywords when no positional argument
  is given.
- **Validation:** exactly one tensor, shape `[B, T, d]` with the batch's `(B, T)` and the
  model's `d`, and device type `mps`. A second call for the same site in one forward is an
  error.
- **Reduction, on MPS:** `xf = x.detach().to(float32)`, then `l2 = xf.square().sum(-1).sqrt()`
  and `nonfinite = (~isfinite(xf)).sum(-1)`. The hook returns `None` and never modifies `x`.
- Hooks do no `.item()`, `.cpu()` or printing. A closure factory binds each site id,
  avoiding Python's loop late-binding bug.
- After each forward, `end_batch()` checks that every site fired exactly once, in the
  expected order. The runner also checks total calls = `sites × batches`, and checks that no
  hook remains attached after the context exits (including after exceptions).

## 3. Observables

For each eligible token `t` at site `s`:

- `n = ‖h‖₂`: raw L2 norm.
- `r = n / √d`: per-coordinate RMS.
- `q = r²`: "mean squared RMS" when averaged. This is not the square of mean RMS.
- `g = n / n_{first site, t}`: amplification relative to the token's own first block
  input. For GPT-2 this input includes positional embeddings.

A ratio is **missing** when the numerator or denominator is nonfinite, or when the
denominator is `≤ ratio_denominator_min = 1e-12`. Missing ratios are counted, never
regularised.

### Velocity (finite differences along depth)

Depth is treated as time, with a unit step per block. Inside the hooks, on MPS and in float32,
each token's residual vector is differenced with the previous one. Only the previous site's
vector and the previous block input are kept, and each difference is reduced at once to one
scalar per token:

- `dx2_block[ℓ] = ‖x_{ℓ+1} − x_ℓ‖²`: the block step, with `x_L` = the pre-final input;
- `dx2_step[s] = ‖h_{s+1} − h_s‖²` for consecutive sites. These alternate between the
  mixer update `u_ℓ − x_ℓ` and the MLP update `x_{ℓ+1} − u_ℓ`.

`velocity_summary.csv` reports two quantities for each block step and each update:

- the **mean squared velocity per coordinate** `⟨‖Δx‖²⟩/d`, with its token-weighted and
  sample-weighted means, median, p05 and p95;
- the relative value `⟨‖Δx‖² / ‖x_start‖²⟩`.

Both are computed for `all_nonpad` and for `excl_position0`. The first-token updates can
dominate the all-token mean.

The block step is the vector sum of the two updates, so its squared norm is not the sum of
their squared norms (there is a cross term `2⟨a, m⟩`). Continuity checks verify these
differences against captured vectors: `recorder_vs_direct.velocity_max_rel_diff`.

### Direction change per layer

From the same hooks, the unit direction `x̂ = x/‖x‖` is differenced along depth:
`du2_block[ℓ] = ‖x̂_{ℓ+1} − x̂_ℓ‖²` and `du2_step[s]` for consecutive sites. This equals
`2(1 − cos θ)` for the angle θ between consecutive states, so it ignores changes of norm.
The value of `‖Δx̂‖ = 2 sin(θ/2)` lies in `[0, 2]`: √2 means the states are orthogonal, 2
means reversed. A direction is undefined (NaN, counted as invalid, never regularised) when
`‖x‖ ≤ 1e-12`.

`direction_summary.csv` gives, per block step or update, per layer and per group (`all_nonpad`,
`excl_position0`):

- the mean and quantiles (p05, p25, median, p75, p95) of `‖Δx̂‖`;
- the mean of `‖Δx̂‖²`;
- the median angle in degrees.

`direction_hist.npz` holds the per-layer distribution on fixed log-spaced edges from 1e-3 to
2, plus a `[0, 1e-3)` bin. It is computed on MPS with `bucketize` and `scatter_add`.

### Norm evolution

The token norm is followed across block inputs `x_0 … x_L` (`x_L` = pre-final input), using
the saved per-token norms and finite differences, with no extra model pass.

- **Per-layer distribution:** of `‖x_ℓ‖` in `norm_evolution_inputs.csv` (quantiles, mean,
  max) and `norm_hist.npz` (log-spaced bins over the observed range). The groups are
  `all_nonpad`, `excl_position0` and `position0`. Position-0 tokens are reported apart because
  their norms are orders of magnitude larger.
- **Per-block log growth:** `g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖)`, with quantiles and the fraction of
  tokens whose norm decreases, in `norm_evolution_steps.csv`. It is missing (counted) when a
  norm is nonfinite or `≤ 1e-12`.
- **Exact split of the squared velocity:** a radial part (change of length) and an angular
  part (rotation):

  `‖x_(ℓ+1) − x_ℓ‖² = (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² + ‖x_(ℓ+1)‖‖x_ℓ‖·‖x̂_(ℓ+1) − x̂_ℓ‖²`.

  It is reported in two ways:
  - **per token:** median and IQR of `radial/‖Δx‖²`, which describes the typical token;
  - **as a ratio of sums over tokens:** this is dominated by the largest moves, for example
    the few tokens that acquire very large norms in the middle of some models.

  The largest relative residual of the identity is recorded as a numerical check; on the
  runs so far it is at most about 2e-4.

## 4. Eligibility, groups and aggregation

- **Eligibility:** `attention_mask == 1`, never `token_id != pad_id`, because EOS and PAD may
  share an id.
- **Groups:**
  - `all_nonpad`
  - `non_special`: excludes token ids in `tokenizer.all_special_ids`, computed from the final
    input ids. The baseline adds no special tokens, but corpus text may contain them.
- **Per site and group** (`summary.csv`):
  - counts: eligible, finite norm, invalid norm, tokens with nonfinite activations, valid and
    invalid amplification ratios;
  - for both L2 and RMS: token-weighted mean, mean of per-sample means, median, population
    std, p05, p95, max;
  - `mean_squared_rms_token_weighted` and its square root, where energy is averaged before
    the square root;
  - `amp_median` and `amp_p95`, which are quantiles of per-token ratios.
- **Quantiles:** linear interpolation between order statistics (NumPy `linear`,
  Hyndman–Fan type 7), in float32. They are implemented with MPS sort and gather in
  `analyze.nan_quantile` and checked against known values and `torch.quantile`.
- **Per position** (`position_summary.csv`): mean and median RMS and L2 over samples, plus
  the number of samples present at each position.
- **All aggregation runs on MPS** in `prenorm-analyze`. Only reduced results are copied to
  the host for CSV/NPZ writing. Plotting performs no aggregation.

## 5. Numerical integrity

Two failure types are tracked separately:

1. nonfinite input components (`activation_nonfinite_count`);
2. a nonfinite norm from finite activations, which is overflow in the squared-norm
   reduction.

Either one marks the run `numerical_status.valid = false` and records the first affected
`(site, sample, position)`. Nothing is clamped or dropped. Summaries report finite-only
statistics together with their exclusion counts.

## 6. Inputs

- **Corpus:** a local JSONL file. The baseline corpus is 64 rows from WikiText-2 raw
  **test**, selected with `prenorm-prepare-data`.
- **Filter:** strip whitespace, then discard rows that are blank, heading-only
  (`^=+\s.*\s=+$`), or shorter than 256 characters.
- **Selection:** `default_rng(0).choice(n, 64, replace=False)`, then sorted by source row.
  The dataset revision, fingerprint, row ids and a SHA-256 hash are recorded in
  `data/wikitext2_test_64.meta.json`.
- **Tokenization:** each model's native tokenizer, `add_special_tokens=False`, right
  truncation to `max_length` (512). No chat template, concatenation or generation.
- **Batching:** batch size 1 by default. Right padding is supported: the pad id is the
  tokenizer's pad token, or else EOS, and embeddings are never resized. Position ids are the
  backbone default `0…T−1`.
- **Isolation:** `use_cache=False`, and no cache or recurrent state is ever passed between
  forwards. For Qwen3.5 the check repeats a sample after an unrelated one and requires
  identical norms.

## 7. Reporting rules

- Report measured growth and amplification over the checkpoint's actual layers. Never label
  a curve "divergent", never fit an exponential as proof of explosion, and never extrapolate
  saturation.
- Keep three things distinct: mean growth, monotonicity of individual trajectories (the
  fraction of tokens whose block-input RMS never decreases), and isolated maxima (location of
  the global maximum, and each token's argmax site).
- p05–p95 bands describe the token distribution. They are not confidence intervals.
- Cross-model figures use RMS against relative depth `ℓ/L`. Token indices from different
  tokenizers are not matched, and width, training, tokenizer and architecture all differ
  between models.

## 8. Low precision (bfloat16) for models too large for float32

Execution precision is float32 unless a configuration sets `model_dtype: bfloat16` (or
`float16`). Measurements and all reductions remain float32 in every case: each observed
tensor is cast before squaring.

**Gate.** A low-precision configuration must name a float32-runnable **proxy** for every
model (`dtype_validation.proxies`). The proxy is a smaller model of the same family, or an
architecture proxy where no smaller sibling exists, e.g. SmolLM2-1.7B for Mistral-7B.

**Validation.** `prenorm-validate-dtype --config C` does the following on the configured
device:
1. audits the proxy at both dtypes;
2. runs it on the same corpus in float32 and in the low dtype, in fresh worker processes;
3. analyses both runs;
4. compares them against thresholds fixed before any comparison was run:

| Quantity (what the figures show) | Threshold |
| --- | --- |
| per site, median token RMS: max relative difference | 2% |
| per block, median direction change `‖Δx̂‖`: max relative difference | 5% |
| per block, mean squared velocity / d excluding position 0: max relative difference | 10% |
| per block, median log norm growth: max absolute difference | 0.02 |
| final/initial amplification, median: relative difference | 5% |

**Per-token differences.** Relative L2 differences per token and site (median, p99, max) are
reported but not gated: individual trajectories can diverge more than the summaries.

**Using the result.** The runner refuses a low-precision model unless a passing report exists
for its proxy with the same dtype, device and torch/transformers versions. Every manifest
records the report. This is evidence about the proxy, not a proof for the larger target,
which cannot be run in float32 on that hardware.

## 9. Devices

- **Mac:** MPS only (`PYTORCH_ENABLE_MPS_FALLBACK=0`). The model is built on the host and moved
  with `.to("mps")`.
- **Colab profiles (`device: cuda`, selected explicitly by `configs/colab_*.yaml`):**
  - TF32 is disabled for matmul and cuDNN, and `float32_matmul_precision="highest"`;
  - placement is `device_map={"": "cuda"}`, one device with no offload.
- **Shared rules:** an unavailable device is an error, and there is never a CPU substitute.
  Definitions, hooks, reductions and outputs are identical on both devices. MPS and CUDA
  float32 results agree to rounding, but they are not bit-identical.

