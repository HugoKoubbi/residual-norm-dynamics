# Implementation brief: residual-stream norms before normalization

Prepared for Hugo Koubbi, 25 September 2026.

Give this file to the coding agent implementing the repository. The companion file `PRENORM_HOOKS_EXPLAINED.md` explains the mathematical observables and the instrumentation. This is a specification, not a report of an executed experiment.

## 1. Goal and scope

Build a small, reproducible Python research repository that loads open-weight pretrained causal language models from Hugging Face and measures the Euclidean norm of **each token's residual-stream vector immediately before every pre-attention and pre-MLP normalization**, plus the input to the final normalization.

The target machine is an Apple Silicon Mac with an M3/M4 chip. Create a project-local `.venv`. Model execution and hidden-state measurements must run on **PyTorch MPS**. Use PyTorch and Hugging Face Transformers so ordinary module hooks can observe the actual pretrained computation.

The baseline studies **depth at fixed weights**, using ordinary text inputs in a single causal forward pass. It is inference only. The primary question is whether residual norms grow, stay roughly stable, or show localized spikes as tokens pass through the network. Generation time, training time, and changing the number of layers are different experiments; they are not part of this implementation.

A finite checkpoint cannot establish divergence as depth tends to infinity. Report observed growth and amplification over its actual layers, without automatically labeling a growing curve “divergent.” Do not classify models with an arbitrary divergence threshold.

Implement the baseline completely. Follow-up research ideas in the companion document are proposals for Hugo to choose later.

## 2. Models, including recent small LLMs

Support these four public, compact **base** checkpoints in the default run, in this order. Inspect the downloaded configuration and the installed Transformers implementation before registering hooks.

| Hugging Face model ID | Normalization | Blocks L | Width d | Role |
| --- | --- | ---: | ---: | --- |
| `openai-community/gpt2` | LayerNorm | 12 | 768 | Standard pre-LayerNorm reference |
| `HuggingFaceTB/SmolLM2-135M` | RMSNorm | 30 | 576 | Small, deeper pre-normalized model |
| `Qwen/Qwen2.5-0.5B` | RMSNorm | 24 | 896 | A second modern model family |
| `Qwen/Qwen3-0.6B-Base` | RMSNorm | 28 | 1024 | Newer dense-transformer reference, Qwen3 generation (2025) |

The dimensions above come from the published configurations [1–3,13]. Read dimensions from each resolved snapshot at runtime; assert the adapter agrees. These examples were selected for modest size and clear sequential residual blocks, not to represent all LLMs. Qwen3 is an explicit addition requested by Hugo; do not deliver only the older checkpoints.

Also implement registry entries/configurations for the following recent models. The larger-model and hybrid-model profiles are separate from the small default run.

| Hugging Face model ID | Blocks / width | Profile | Planning note |
| --- | --- | --- | --- |
| `Qwen/Qwen3-1.7B-Base` | 28 / 2048 | `recent_larger` | Same Qwen3 adapter; about 6.8 GB of float32 parameter storage |
| `HuggingFaceTB/SmolLM3-3B-Base` | 36 / 2048 | `recent_larger` | 2025 family; dedicated SmolLM3 adapter; about 12 GB float32 parameters |
| `Qwen/Qwen3.5-0.8B-Base` | 24 / 1024, text backbone | `recent_hybrid` | 2026 family; prioritize this hybrid compatibility test |
| `Qwen/Qwen3.5-2B-Base` | 24 / 2048, text backbone | `recent_hybrid_larger` | Same hybrid adapter; run after the 0.8B model passes |

These IDs/configurations are verified in [14–20]. All selected checkpoints are base variants; do not silently substitute the post-trained variant without `-Base`. Record the actual loaded parameter count and checkpoint training stage. For Qwen3.5, the marketed size refers to the language model; a loaded multimodal wrapper includes additional weights.

The standard dense models are **plausible MPS candidates based on their implementations**, not hardware-certified by this document. Validate every selected model on the actual Mac. Use roughly 16 GB or more unified memory as a conservative starting target for the small profile; prefer 24–32 GB or more for the float32 larger profile. These are planning suggestions, not peak-memory measurements or hard support boundaries. Dtype changes, if needed, remain explicit and validated.

### Qwen3.5 compatibility profile

Qwen3.5 is included as a 2026 research target with **conditional MPS support**, not as a promised drop-in replacement. Its text stack mixes linear-attention Gated DeltaNet blocks and full-attention blocks [17–19].

Implement a short compatibility command/configuration before its corpus run. Use text-only inputs, native Transformers classes, float32, no cache, and the official PyTorch reference computation with optional accelerated kernels disabled. A PyTorch reference implementation on MPS is acceptable; CPU fallback is not. `attn_implementation='eager'` addresses full attention and does not by itself settle DeltaNet compatibility. Confirm convolution, recurrence, and any triangular-solve operations used by the pinned release actually execute on MPS.

Its saved checkpoint has a multimodal configuration. Use the supported native text-only loading route when it correctly restores all text weights, or the native conditional-generation wrapper with text-only inputs. Inspect loading diagnostics: no missing/reinitialized text weights, and no ad hoc key rewriting that changes the model. Get the language backbone and nested text dimensions from the loaded implementation, and keep the actual loaded module on MPS. Avoid evaluating an LM head or a vision tower unnecessarily. Confirm a short direct-backbone call agrees with the text path of the official wrapper.

Relative to the resolved language backbone, target `layers[ell].input_layernorm`, `layers[ell].post_attention_layernorm`, and `norm`. Record their full resolved module paths. Label the first site **`pre_mixer`**, with `block_type=linear_attention` or `full_attention`; retain `pre_mlp` and `pre_final`. Do not present every first site as ordinary softmax attention. Also record its RMSNorm scale parameterization rather than assuming that a stored weight is the effective multiplicative gain.

If native MPS execution fails, save a compatibility report with the exact operation, versions, dtype and traceback, mark this profile unsupported on that environment, and complete the dense-model experiment. Do not use CPU offload, switch to MLX/GGUF, replace DeltaNet with attention, or patch a numerical kernel merely to make a success claim. No new metric or research hypothesis is introduced by this compatibility work.

**RMSNorm is not LayerNorm.** The experiment covers the broader pre-normalization architecture, with the normalization type recorded in every model manifest and plot. GPT-2 provides the literal LayerNorm case. Cross-model differences are descriptive: width, training, tokenizer, and architecture all change together.

Start with the default float32 configuration. Approximate parameter storage is 0.5 GB for GPT-2, 0.54 GB for SmolLM2-135M, 2 GB for Qwen2.5-0.5B, and 2.4 GB for Qwen3-0.6B at four bytes per parameter, before loading overhead, buffers, activations, and the operating system. These are arithmetic estimates, not measured peak-memory requirements. Run one model at a time; do not promise that an unspecified Mac memory size will fit every configuration.

## 3. Exact measurement sites

For block index `ell = 0, ..., L-1`, write the sequential residual computation as

\[
u_\ell=x_\ell+\operatorname{Attn}_\ell(N_{\ell,1}(x_\ell)),
\qquad
x_{\ell+1}=u_\ell+\operatorname{MLP}_\ell(N_{\ell,2}(u_\ell)).
\]

Here `x_ell` contains a vector for every token; attention also depends on the other causally available positions. The three site types are:

| Site label | Tensor being observed | Index convention |
| --- | --- | --- |
| `pre_attn` | `x_ell`, input to the block's first norm | `layer = ell` |
| `pre_mlp` | `u_ell`, after attention addition, input to the second norm | `layer = ell` |
| `pre_final` | `x_L`, after the last MLP addition, before final norm | `layer = L` |

For standard dense **`AutoModelForCausalLM` wrapper instances**, use the following explicit adapters [4–6,15–16]:

| Family | First norm | Second norm | Final norm | Backbone to call |
| --- | --- | --- | --- | --- |
| GPT-2 | `transformer.h[ell].ln_1` | `transformer.h[ell].ln_2` | `transformer.ln_f` | `model.transformer` |
| SmolLM2 / Llama | `model.layers[ell].input_layernorm` | `model.layers[ell].post_attention_layernorm` | `model.norm` | `model.model` |
| Qwen2.5 / Qwen2 | `model.layers[ell].input_layernorm` | `model.layers[ell].post_attention_layernorm` | `model.norm` | `model.model` |
| Qwen3 | `model.layers[ell].input_layernorm` | `model.layers[ell].post_attention_layernorm` | `model.norm` | `model.model` |
| SmolLM3 | `model.layers[ell].input_layernorm` | `model.layers[ell].post_attention_layernorm` | `model.norm` | `model.model` |

The path names in the three norm columns are relative to the causal-LM wrapper. In the last column, the variable `model` denotes that wrapper. `post_attention_layernorm` is still a **pre-MLP** norm: its name alone does not mean the block is post-LayerNorm.

Use `register_forward_pre_hook(..., with_kwargs=True)` on these norm modules. Inspect the incoming `[B, T, d]` tensor. An output hook measuring a norm module's output would answer a different question. Registering every `nn.LayerNorm` found by a name search would miss custom RMSNorm classes and can capture unrelated normalization sites.

Qwen3 also normalizes queries and keys inside attention. Exclude `self_attn.q_norm` and `self_attn.k_norm`: those inputs are head features, not the residual-stream vectors requested here. Apply the same exclusion to internal mixer norms in Qwen3.5. For the hybrid profile use Section 2's `pre_mixer` semantics and loader instead of forcing the standard-wrapper mapping above.

The adapter must return an ordered site list and the backbone. Check `2*L+1` distinct module objects, expected shapes, and exactly one invocation per site per measured forward. Unsupported architectures should raise a descriptive error, not be instrumented heuristically.

Call the backbone directly to avoid allocating the vocabulary-sized logits tensor. Load the causal-LM wrapper normally; do not modify weights or delete layers. The complete wrapper remains on MPS. Do not use `output_hidden_states=True` as the main measurement API: its entries are model/version dependent, do not directly expose both sites in each block, and may include a final normalized state [10].

## 4. Observables and aggregation

For every real input token `t`, compute on MPS, reducing over **the last dimension only**:

\[
n_{s,t}=\|h_{s,t}\|_2,\qquad
r_{s,t}=\frac{n_{s,t}}{\sqrt d},\qquad
q_{s,t}=r_{s,t}^2.
\]

Here `s` identifies one measurement site. Report both raw L2 norm `n` and per-coordinate RMS `r`. Width normalization removes the elementary square-root-of-width factor; it does not make different models a controlled comparison.

Also compute per-token amplification relative to that token's first pre-attention input:

\[
g_{s,t}=\frac{n_{s,t}}{n_{\mathrm{pre\_attn},0,t}}.
\]

Use the actual first pre-attention state as the denominator. For GPT-2 this includes positional embeddings; it is not the word embedding lookup alone. Ratios with a nonfinite numerator/denominator or a denominator at most `1e-12` must be marked missing and counted, rather than being silently regularized. Expose and record this numerical threshold.

Required summaries for each site and token group:

- Number of eligible tokens, finite norms, invalid norms, and valid amplification ratios.
- Mean, median, population standard deviation, p05, p95, and maximum of L2 norm and RMS.
- Mean of `q`, explicitly labeled “mean squared RMS”; it is not the square of mean RMS.
- Median and p95 of per-token amplification.
- Both a pooled token-weighted mean and a mean of per-sample means, with clear labels. Longer samples otherwise have more weight.

The baseline has no automatically inserted special tokens. Nevertheless save a special-token mask from the final input IDs. Report all nonpadding tokens and the subset excluding special-token IDs. Preserve first-token and last-token identities and positions so a few unusual positions cannot be hidden by averaging. Pad eligibility is determined by the **attention mask**, never by `token_id != pad_id`; EOS and PAD may share an ID.

Store the per-token scalar norms, not just summaries. This allows later inspection without rerunning the models. Do not pool different model families or different site types into one unlabeled curve.

### Numerical integrity

Cast the observed tensor to float32 **before** the reduction, still on MPS. For example, `xf = x.detach().to(dtype=torch.float32)` followed by `xf.square().sum(dim=-1).sqrt()` measures one L2 norm per token. This operation creates a temporary measurement tensor; it must not alter `x`.

Track the number of nonfinite input components per token separately from whether the resulting norm is finite. Finite activations can still produce an overflow in a squared-norm reduction; do not confuse this with nonfinite activations. If either occurs, preserve diagnostic records, flag the run as numerically invalid, and report the first affected site/sample/position. Any finite-only summaries must show their exclusions. Do not clamp activations, silently drop failures, or interpret numerical overflow as evidence for an infinite-depth theorem.

## 5. MPS and environment contract

Provide `scripts/setup_env.sh` using a native arm64 Python 3.12 installation and Python's built-in `venv`. It should be rerunnable, preserve a valid existing environment, and report a wrong interpreter or architecture clearly. A README walkthrough should contain the equivalent commands:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

If Python 3.12 is unavailable, explain how to install a native interpreter rather than using a Rosetta/x86 interpreter or modifying system Python automatically. Add `.venv/` to `.gitignore`.

Declare dependencies in `pyproject.toml`: `torch`, `transformers`, `huggingface_hub`, `safetensors`, `datasets`, `numpy`, `matplotlib`, and a YAML reader such as `PyYAML`; use `pytest` for the focused correctness tests. Avoid adding distributed-training or GPU-server frameworks.

Choose compatible stable releases, verify on the target Mac, then save an exact dependency lock or pinned requirements file and document how to recreate the environment from it. Do not claim compatibility from a version number alone or leave reproducibility dependent on “latest.” Resolve the dtype-loading keyword against that pinned Transformers version (`dtype` or the older `torch_dtype` API).

Implement `prenorm-check-env` with these requirements:

1. Record macOS version, chip/architecture, total unified memory, Python executable/version, and package versions. Check `torch.backends.mps.is_built()` and `is_available()` [8]. If MPS is unavailable, abort model execution with a useful error.
2. The only supported inference device is `torch.device('mps')`. No automatic CPU/CUDA selection, `device_map='auto'`, CPU offload, or fallback runner.
3. Set `PYTORCH_ENABLE_MPS_FALLBACK=0` **before Python imports torch**, e.g. in `scripts/run_mps.sh`. Direct CLI entry points must reject an inherited value of `1`. Unsupported MPS operations should fail visibly [9].
4. Default to float32 for model execution and norm measurement. Upcasting checkpoint weights does not recover precision absent from their saved values. Optional float16/bfloat16 settings require an actual small forward on this Mac and a recorded comparison against float32; never silently switch dtype. No float64 MPS tensors.
5. Load with `trust_remote_code=False`, safetensors, no quantization, and `attn_implementation='eager'` for these supported families. This favors inspectability and compatibility at the chosen short context length. Do not enable compilation, fused replacement kernels, or an automatic attention-backend fallback.
6. Move the full model explicitly to MPS. Verify every parameter and registered tensor buffer after loading, and each observed activation when its hook runs. Move input IDs, attention masks, and any supplied position IDs to MPS. Construct numerical work tensors on the correct device explicitly.
7. Run `model.eval()` and `torch.inference_mode()`. Pass `use_cache=False`, `output_attentions=False`, and `output_hidden_states=False`. Disable gradient checkpointing if enabled. Seed dataset selection and any other stochastic choices; do not promise cross-version bitwise reproducibility.

“MPS execution” applies to neural-network work and tensor measurements. Text tokenization, downloading/deserializing checkpoint files, file writing, and rendering figures are host operations. These ordinary host tasks are not a CPU inference fallback. Host copies are allowed only for already reduced result arrays and input metadata needed for serialization. Keep numeric aggregation/quantiles in the analysis command on MPS as well; do not solve an unsupported reduction by secretly moving hidden states or measurement calculations to CPU.

If a high-level quantile API is unsupported on the pinned MPS stack, implement the same defined quantile using supported MPS sorting/indexing and linear interpolation, with a small known-value check. Keep quantile convention and float32 dtype explicit.

Begin with batch size 1, at most 512 tokens, one model per process. A dedicated smoke config uses 2 short inputs capped at 64 tokens. Log memory observations where available using public `torch.mps` APIs. Synchronize MPS before and after timed forward passes. Measurement time includes hook work; report download/load time separately. If a configuration runs out of memory, preserve the failure and propose a named smaller configuration; do not silently alter the requested sequence length, dtype, or device. Successful smaller runs have separate manifests.

## 6. Repository layout and responsibilities

Use an installable `src/` package and thin command-line entry points. The following file mapping is intentional; retain the separation even if minor names change.

| Path | Responsibility |
| --- | --- |
| `README.md` | Setup, run order, interpretation, tested hardware and limitations |
| `pyproject.toml` | Package metadata, dependencies, CLI entry points |
| `requirements-macos-arm64.lock` or equivalent | Exact environment after validation |
| `.gitignore` | Ignore `.venv/`, caches, downloaded weights, and generated runs |
| `scripts/setup_env.sh` | Create/install the local virtual environment |
| `scripts/run_mps.sh` | Set the MPS fallback policy before Python starts; invoke CLI |
| `configs/smoke.yaml` | GPT-2, 2 short fixtures, max 64 tokens |
| `configs/baseline.yaml` | The four small dense models, shared corpus, defaults below |
| `configs/recent_larger.yaml` | Qwen3-1.7B-Base and SmolLM3-3B-Base, explicit memory/dtype settings |
| `configs/recent_hybrid.yaml` | Qwen3.5-0.8B-Base, compatibility check then the same measurements |
| `configs/recent_hybrid_larger.yaml` | Qwen3.5-2B-Base after small-hybrid compatibility is established |
| `src/prenorm_probe/device.py` | MPS checks, dtype checks, device assertions |
| `src/prenorm_probe/download_models.py` | Resolve model revisions and download snapshots |
| `src/prenorm_probe/load_models.py` | Offline model/tokenizer loading and placement |
| `src/prenorm_probe/adapters.py` | Explicit family-specific sites and backbone mapping |
| `src/prenorm_probe/data.py` | Corpus preparation, tokenization, IDs, masks, batching |
| `src/prenorm_probe/measure.py` | Hook lifecycle and per-token numerical measurements |
| `src/prenorm_probe/run.py` | Orchestration, warm-up, inference loop, run completion |
| `src/prenorm_probe/results.py` | Schemas, compact array serialization, manifests |
| `src/prenorm_probe/analyze.py` | Load saved scalars and compute MPS summaries |
| `src/prenorm_probe/plot.py` | Figures from saved summaries/scalar arrays |
| `data/smoke_inputs.jsonl` | Small, original, fixed text fixtures |
| `tests/` | Focused measurement-correctness tests described below |
| `docs/measurement_protocol.md` | Definitions, site mapping, assumptions, reporting rules |

The core measurement logic belongs in `measure.py`, independent of downloading, plotting, and CLI argument parsing. Suggested interfaces are `resolve_sites(model)`, a `NormRecorder` context manager, and `measure_batch(backbone, batch, recorder)`. Keep the implementation readable; no notebook-only workflow or large plugin abstraction.

## 7. Downloading and reproducibility

Keep acquisition separate from execution. `download_models.py` should use `huggingface_hub` to resolve a requested revision to a full commit SHA and download that exact snapshot, including config, tokenizer files, safetensors weights, and shard index if needed [11]. Download only the chosen checkpoint format, not every alternative framework weight file. Reuse the cache.

Write `models.lock.json` with model ID, requested revision, resolved SHA, local snapshot path, and required file list. Pin tokenizer and model to the same snapshot. A mutable `main` reference may be resolved at download time, but every actual run must use the recorded immutable revision. Do not invent SHAs in example configuration.

`load_models.py` must load from the locked local snapshot using `local_files_only=True`. It must not opportunistically fetch a newer model while measuring. Use existing user authentication if necessary; never put access tokens in configuration or logs. The proposed public models should not require a gated-model flow.

Run manifests must include the resolved configuration, model SHA, tokenizer settings, corpus hash and selected source rows, package versions, code commit (or explicit uncommitted state), seed, dtype, device, attention implementation, architecture dimensions, site list, and start/end/completion status. Save actual effective values, not just defaults.

## 8. Inputs and baseline protocol

Support a local UTF-8 JSONL corpus with one `{"id": "...", "text": "..."}` record per sample. Bundle original short fixtures for smoke tests, so checking the recorder does not depend on a dataset download.

For the first substantive run, provide a separate corpus-preparation command using `Salesforce/wikitext`, configuration `wikitext-2-raw-v1`, test split [12]. Resolve and record the dataset revision and fingerprint. Discard blank rows, obvious heading-only rows, and rows shorter than 256 characters after stripping. Record the exact filtering rule. Select 64 eligible rows without replacement with seed 0; sort selected rows by their source index for a stable run order. If fewer qualify, fail clearly instead of changing selection silently. Preserve source row IDs and write the exact selected texts once to JSONL, with a SHA-256 hash and dataset attribution.

This is a small reproducible corpus of text excerpts, not 64 guaranteed independent documents. Its purpose is a first measurement, not universal claims about language. Support replacing it with Hugo's own corpus without editing the measurement code.

Use the **same selected raw texts** for every selected model, tokenize separately with each native tokenizer, set `add_special_tokens=False`, and truncate on the right to at most 512 tokens. Record token IDs and actual lengths. Do not concatenate unrelated rows, apply a chat template, or generate continuations in the baseline. These are base-model forwards.

The batch-size-one default needs no padding. The data and measurement code must nevertheless support right padding for batching: always pass an attention mask; if no pad token exists, reuse an existing EOS token for padding without resizing embeddings, and retain mask-based exclusion. Do not pass tokenizer fields that the selected backbone does not support. Record any explicit position-ID convention.

Before measurement, run one short warm-up without the recorder attached. Then process the fixed inputs in stable order. Never pass a cache or recurrent state from one sample to another; ensure any hybrid-model state is reset. A token is identified by `(model revision, sample ID, input position)` and tracked through all sites. Token indices from different tokenizers are not semantically matched tokens; cross-model figures must not imply otherwise.

## 9. Hook lifecycle and memory behavior

Register hooks only around measured forwards, using handles removed in `finally` or a context manager. For each batch, supply the recorder with sample IDs, the **original two-dimensional** attention mask, and special-token/position metadata. The mask passed internally to attention may be four-dimensional; it is not the recorder's eligibility mask.

The pre-hook should extract the input from `args[0]`, or a validated `hidden_states`/`input` keyword when appropriate. Validate one tensor with shape `[B,T,d]`, MPS device, and the expected dimensions. Return `None`, and never modify the input in place. Bind site metadata using a factory/closure that avoids Python's loop-variable late-binding bug.

Reduce to `[B,T]` norm arrays immediately and retain only those arrays plus small diagnostic arrays on MPS. Do not append full `[B,T,d]` states to a Python list, clone every hidden state, or retain an autograd graph. Cast/detach without changing the actual forward precision.

At batch end, check the expected ordered hook calls, stack the compact arrays, select nonpadding tokens, and transfer compact arrays for writing. Avoid `.item()`, printing, or `.cpu()` inside each hook; they can repeatedly synchronize the GPU. A bounded batch buffer is sufficient. Clean up references between models and do not make `empty_cache()` part of every layer's forward.

No main-run model surgery, custom forward replacement, or stopping the forward early. The final-normalization pre-hook is how the last unnormalized residual is captured.

## 10. Saved outputs and figures

Each invocation creates a new run directory. Reuse must be explicit and validated against manifest identity; no accidental overwrite of earlier results. A partially completed run is marked incomplete and excluded from default comparisons.

Required outputs per model:

| File | Content |
| --- | --- |
| `manifest.json` | Provenance, config, hardware, numerical status, completion |
| `sites.json` | Ordered site IDs, module paths/classes, layer indices, norm kind/epsilon |
| `samples.jsonl` | Sample IDs, source rows, token counts, corpus references |
| `token_norms.npz` | Compact numeric arrays described below; no pickled objects |
| `summary.csv` | Defined per-site/group statistics and all exclusion counts |
| `position_summary.csv` | Per-site, per-position means/medians and sample counts |
| `report.md` | Measured findings, checks, caveats, and links to figures |
| `figures/` | PNG and vector PDF versions of the core plots |

One workable NPZ schema concatenates valid tokens across samples: `l2[site, token]` as float32, `activation_nonfinite_count[site, token]`, and one-dimensional arrays `sample_index`, `position`, `input_ids`, and `is_special`. The common `token` axis must stay aligned across all sites. Save site order and width in JSON. RMS, energy, amplification, and norm-finiteness flags can then be derived. Read NPZ files with `allow_pickle=False`.

Required plots:

1. Mean and median token RMS versus block index, with separate pre-attention and pre-MLP series. Mark pre-final at `L` explicitly. Add the p05–p95 **token distribution** band; it is not a confidence interval.
2. The corresponding raw L2-norm plot. Allow a logarithmic y-axis with zero/invalid values handled explicitly.
3. Median/p95 per-token amplification versus site/depth, including final/initial amplification. A ratio of medians is not the median of per-token ratios.
4. Depth-by-token-position RMS heatmap, at least for pre-attention sites plus pre-final. Mask absent positions and report how many samples contribute to each position.
5. Individual token-depth trajectories for a fixed seeded subset chosen independently of the observed norm values, including first/last positions for example inputs.

Plots must state model ID/revision, normalization kind, dtype, sample/token count, and site semantics in the figure or accompanying caption. Cross-model overlays use RMS and optionally relative depth `ell/L`, while retaining per-model plots with actual layer indices. Include a small table of final/initial amplification and first locations of any numerical failures.

The report describes whether growth is broad across tokens, concentrated in a tail, or localized to positions/layers. It must distinguish mean growth, monotonicity of individual trajectories, and isolated maxima. Do not infer saturation beyond observed depth or fit an exponential and call it proof of explosion.

## 11. Focused correctness checks

These tests protect the scientific observable; avoid unrelated test scaffolding.

1. **Known tensor:** use an MPS tensor containing `[3,4]` and `[0,0]`. The recorder returns L2 norms 5 and 0, and RMS `5/sqrt(2)` and 0. Check masks, shape, and an explicitly zero initial-norm ratio.
2. **Correct side of the norm:** a small explicit pre-norm residual block has independently computed pre-attention, pre-MLP, and final inputs. Compare the recorder with these intermediates. Make input and normalized-output norms visibly different, so an output-hook mistake cannot pass.
3. **Non-interference and cleanup:** for a short pretrained GPT-2 input on MPS, compare the backbone's final output with and without measurement hooks using a tight, documented float32 tolerance. Confirm hooks are removed after success and after an exception. Audit the call counts; no extra calls on the next uninstrumented run.
4. **Real architecture sites:** smoke-test each selected checkpoint with expected `2L+1` sites, correct order/classes, MPS activations, and `[B,T]` measurements. Assert Qwen3's Q/K norms are absent. For Qwen3.5 verify block-type labels, text-weight loading, and the native reference path. For a tiny validation input only, temporarily compare each block's output with the next block's pre-attention/pre-mixer input, and the last block's output with the pre-final input. This validates continuity without storing vectors in the main run.
5. **Padding and aggregation:** padded positions with very large synthetic activations do not affect results. A valid EOS token remains eligible when EOS is also PAD. Check that energy is averaged before square-rooting if reporting an energy-derived quantity, and that token-weighted and sample-weighted means differ as expected for unequal lengths.
6. **Failure visibility and sample isolation:** a nonfinite synthetic activation is counted and flagged; missing/duplicate sites and device mismatch fail clearly. For a hybrid model, repeating a short sample after an unrelated input must reproduce its original measurements within tolerance, detecting leaked recurrent state. A non-MPS environment must not execute a CPU substitute and call the experiment successful.

Keep tensor/model tests on MPS. In a Linux CI environment, explicitly skip them with a reason; a skip is not evidence of Mac validation. Pure file/schema checks can run on the host. If the agent cannot access the Mac, finish the repository and state exactly which MPS checks remain unexecuted.

## 12. Required command-line workflow

Implement and document a workflow with these entry-point names (equivalent arguments are acceptable if the README is consistent):

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
bash scripts/run_mps.sh prenorm-check-env
prenorm-download --config configs/baseline.yaml
prenorm-prepare-data --config configs/baseline.yaml
bash scripts/run_mps.sh prenorm-run --config configs/smoke.yaml
bash scripts/run_mps.sh pytest -q
bash scripts/run_mps.sh prenorm-run --config configs/baseline.yaml
bash scripts/run_mps.sh prenorm-analyze --run-dir runs/ACTUAL_RUN_ID
prenorm-plot --run-dir runs/ACTUAL_RUN_ID
```

`ACTUAL_RUN_ID` is replaced by the path printed by the runner. Analysis operates entirely from saved scalars and manifests and does not reload weights. `prenorm-run` should spawn a fresh worker per model or otherwise demonstrate complete release of the previous model. Plotting should not import or load the model.

Baseline effective defaults: `seed=0`, `device=mps`, `model_dtype=float32`, `measurement_dtype=float32`, `batch_size=1`, `max_length=512`, `num_samples=64`, `add_special_tokens=false`, `use_cache=false`, `attention=eager`, and all three site types. Save resolved settings to every run, including overrides.

The same CLI accepts the recent-model profiles. Add `prenorm-check-model --config configs/recent_hybrid.yaml` for the small native MPS forward and site audit. Download only the explicitly selected profiles. Implement recent-model support and its commands as part of this task; running the larger profiles depends on the available Mac memory, and running the hybrid corpus profile depends on its compatibility result. In hybrid plots, substitute `pre_mixer` for `pre_attn` and annotate the block types. Unsupported profiles remain visible in the handoff.

The agent's handoff should contain the implemented repository, exact setup commands, the tested dependency lock, executed checks, actual output paths, and a short evidence-based report from a completed smoke/full run when the Mac is available. Do not fabricate runtime, memory, or scientific results. No additional research experiments should be launched without Hugo selecting them.

## Sources and implementation references

Model configurations and implementations were inspected on 25 September 2026. The links below can change; the implementation must resolve and record the versions it actually uses.

1. [GPT-2 configuration](https://huggingface.co/openai-community/gpt2/blob/main/config.json).
2. [SmolLM2-135M configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json).
3. [Qwen2.5-0.5B configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json).
4. [Transformers GPT-2 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py).
5. [Transformers Llama implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py).
6. [Transformers Qwen2 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py).
7. [PyTorch module hooks](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_pre_hook).
8. [PyTorch MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html).
9. [PyTorch MPS environment variables](https://docs.pytorch.org/docs/stable/mps_environment_variables.html).
10. [Transformers model outputs](https://huggingface.co/docs/transformers/main_classes/output).
11. [Hugging Face snapshot downloading](https://huggingface.co/docs/huggingface_hub/guides/download).
12. [WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext).
13. [Qwen3-0.6B-Base configuration](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/main/config.json).
14. [Qwen3-1.7B-Base configuration](https://huggingface.co/Qwen/Qwen3-1.7B-Base/blob/main/config.json).
15. [Transformers Qwen3 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py).
16. [SmolLM3-3B-Base configuration](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base/blob/main/config.json) and [Transformers implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/smollm3/modeling_smollm3.py).
17. [Qwen3.5-0.8B-Base model card](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) and [configuration](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/blob/main/config.json).
18. [Transformers Qwen3.5 usage and text-only classes](https://huggingface.co/docs/transformers/model_doc/qwen3_5).
19. [Transformers Qwen3.5 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py).
20. [Qwen3.5-2B-Base model card](https://huggingface.co/Qwen/Qwen3.5-2B-Base) and [configuration](https://huggingface.co/Qwen/Qwen3.5-2B-Base/blob/main/config.json).
