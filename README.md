# prenorm-probe

This project measures the Euclidean norm of **every token's residual-stream vector
immediately before each normalization** in open-weight pretrained causal LMs. At every
block it records the input of the pre-attention (or pre-mixer) norm and of the pre-MLP
norm, and it also records the input of the final norm. All model execution and all
numerical measurement run on **PyTorch MPS** on Apple Silicon.

- **Scope:** inference only, fixed pretrained weights, one causal forward per text. The
  question is how residual norms evolve **across depth** in each checkpoint.
- **Out of scope:** generation, training, and changing the number of layers.
- **Specification:** [`PRENORM_EXPERIMENT_AGENT_BRIEF.md`](PRENORM_EXPERIMENT_AGENT_BRIEF.md).
- **Background:** [`PRENORM_HOOKS_EXPLAINED.md`](PRENORM_HOOKS_EXPLAINED.md).
- **Exact definitions:** [`docs/measurement_protocol.md`](docs/measurement_protocol.md).

## Setup

You need an Apple Silicon Mac and a **native arm64 Python 3.12**.

```bash
bash scripts/setup_env.sh          # creates .venv, installs the validated lock
source .venv/bin/activate
```

`setup_env.sh` can be rerun safely. It keeps a valid existing `.venv`, and it stops with
an error if the interpreter is not 3.12 or is x86/Rosetta. It never modifies system
Python.

If you have no Python 3.12, install a native one with any of these:

- `brew install python@3.12`
- `uv python install 3.12`, which is what the validated Mac used
- the universal2 installer from python.org

Then pass it explicitly: `PYTHON=/path/to/python3.12 bash scripts/setup_env.sh`.

These are the manual equivalents:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-macos-arm64.lock   # exact validated versions
python -m pip install --no-deps -e '.[dev]'
```

To re-resolve from the version ranges in `pyproject.toml` instead of the lock, use
`python -m pip install -e '.[dev]'`, or `LOCKED=0 bash scripts/setup_env.sh`. Validate the
result on your Mac before relying on it.

## Run order

```bash
bash scripts/run_mps.sh prenorm-check-env                        # hardware, versions, MPS
prenorm-download --config configs/baseline.yaml                  # resolve SHAs, write models.lock.json
prenorm-prepare-data --config configs/baseline.yaml              # WikiText-2 test, 64 rows, hashed
bash scripts/run_mps.sh prenorm-run --config configs/smoke.yaml  # GPT-2, 2 fixtures, 64 tokens
bash scripts/run_mps.sh pytest -q
bash scripts/run_mps.sh prenorm-run --config configs/baseline.yaml
bash scripts/run_mps.sh prenorm-analyze --run-dir runs/ACTUAL_RUN_ID
prenorm-plot --run-dir runs/ACTUAL_RUN_ID
```

`ACTUAL_RUN_ID` is the directory printed by `prenorm-run`.

- **`scripts/run_mps.sh`** sets `PYTORCH_ENABLE_MPS_FALLBACK=0` before Python starts. The
  package also refuses to import when that variable is set to anything else, so an
  unsupported MPS op fails visibly instead of silently running on the CPU.
- **`prenorm-run`** starts a fresh worker process for each model.
- **`prenorm-analyze`** works only from saved scalars and manifests, and does its
  statistics on MPS.
- **`prenorm-plot`** imports neither torch nor any model.

### Recent-model profiles

| Config | Models | Notes |
| --- | --- | --- |
| `configs/recent_larger.yaml` | Qwen3-1.7B-Base, SmolLM3-3B-Base | float32 weights are about 6.8 GB and 12 GB (arithmetic, not measured peaks); 24–32 GB+ unified memory suggested. Named fallback: `recent_larger_256.yaml` |
| `configs/recent_hybrid.yaml` | Qwen3.5-0.8B-Base | Gated DeltaNet + full-attention hybrid; needs a passing compatibility report |
| `configs/recent_hybrid_larger.yaml` | Qwen3.5-2B-Base | run only after the 0.8B profile passes |

```bash
prenorm-download --config configs/recent_hybrid.yaml
bash scripts/run_mps.sh prenorm-check-model --config configs/recent_hybrid.yaml   # native MPS audit
bash scripts/run_mps.sh prenorm-run --config configs/recent_hybrid.yaml
```

`prenorm-check-model` works for any config and writes `compat_reports/<model>_<time>.json`.
It checks:

- the site audit: `2L+1` sites, classes, order, block types, and no Q/K or mixer-internal
  norms;
- activations on MPS;
- block-to-block continuity;
- the recorder against norms computed directly;
- sample isolation;
- for Qwen3.5 only: that no accelerated-kernel package is present, bit-equality of every
  text weight with the official `Qwen3_5ForConditionalGeneration` wrapper, and agreement of
  its text path.

When a check fails, the report stores the exception, the failing frame, the versions and
the dtype. The hybrid corpus run refuses to start unless a passing report exists for the
same snapshot SHA and the same torch/transformers versions.

If a model runs out of memory, the manifest records the failure and names a smaller
configuration (`smaller_fallback_config`). Nothing is changed automatically.

### Reference size families

Each family keeps one architecture and one tokenizer while the size changes. That is a
more controlled comparison than comparing across families, but width, depth and training
still change together.

| Config | Models | float32 weights | Where |
| --- | --- | --- | --- |
| `ref_gpt2` | gpt2, -medium, -large, -xl (L = 12/24/36/48) | 0.5–6.2 GB | Mac |
| `ref_smollm2` | SmolLM2-135M, -360M, -1.7B | 0.5–6.8 GB | Mac |
| `ref_qwen2_5` | Qwen2.5-0.5B, -1.5B, -3B | 2–12.4 GB | Mac |
| `ref_qwen3` | Qwen3-0.6B/1.7B/4B-Base | 2.4–16 GB | Mac (4B near the MPS limit; fallback `ref_qwen3_256`) |
| `ref_qwen3_5` | Qwen3.5-0.8B/2B/4B-Base (hybrid) | 3–17 GB | Mac, after `prenorm-check-model` |
| `colab_7b` | Qwen2.5-7B, Qwen3-8B-Base, Mistral-7B-v0.3, Qwen3.5-9B-Base | 29–36 GB | Colab, 80 GB GPU |
| `colab_14b` | Qwen2.5-14B, Qwen3-14B-Base | ~59 GB | Colab, 80 GB GPU |
| `mac_bf16_large` | Qwen2.5-7B, Mistral-7B-v0.3, Qwen3.5-9B-Base | **bfloat16**, 14.5–19 GB | Mac, after `prenorm-validate-dtype` |
| `colab_bf16_xl` | Qwen2.5-32B, Mistral-Small-24B-Base-2501 | **bfloat16**, 47–66 GB | Colab, 80 GB GPU, after `prenorm-validate-dtype` |

Models I left out:

- **Llama 3.x:** gated behind Meta's licence.
- **OLMo-2:** its norm comes *after* each sublayer, so there is no pre-norm input to measure.
- **Pythia / GPT-NeoX and Phi:** attention and MLP run in parallel, not sequentially.

Each of these would need its own adapter rather than a heuristic.

To compare models across several runs, for example Qwen3 from 0.6B on the Mac to 14B on
Colab:

```bash
prenorm-compare --run-dirs runs/<ref_qwen3> runs/<colab_run> \
    --models Qwen/Qwen3-0.6B-Base Qwen/Qwen3-1.7B-Base Qwen/Qwen3-4B-Base Qwen/Qwen3-8B-Base Qwen/Qwen3-14B-Base \
    --out runs/compare_qwen3
```

### Larger models in bfloat16 (validated against float32)

Above about 4B parameters, float32 weights no longer fit the Mac's MPS working set (about
22.9 GB). Above about 18B, they no longer fit an 80 GB GPU. Those models run with
`model_dtype: bfloat16`; norms, velocities and directions are still computed in float32.

The brief only allows lower precision after a recorded comparison against float32. Because
the large model itself cannot run in float32 on that hardware, the comparison is made on a
**proxy** of the same family, listed per model in the config:

Proxies and validation results (validated on the Mac with MPS, 2026-10-22):

| Large model | Proxy | Max relative difference, float32 → bf16 | Result |
| --- | --- | --- | --- |
| Qwen2.5-7B | Qwen2.5-3B | RMS 0.8%, direction 0.3%, velocity 1.9% | passed |
| Mistral-7B | SmolLM2-1.7B (Llama-style architecture; no smaller Mistral base model exists) | RMS 0.2%, direction 0.3%, velocity 0.4% | passed |
| Qwen3.5-9B | Qwen3.5-4B | RMS 0.07%, direction 0.2%, velocity 0.3% | passed |
| Qwen3-8B | Qwen3-4B | RMS 0.1%, direction 0.1%, **velocity 11.7% at block 16** | **failed** (threshold 10%) |
| Qwen2.5-32B (Colab) | Qwen2.5-14B | to be validated on CUDA in the notebook | — |
| Mistral-Small-24B (Colab) | Mistral-7B | to be validated on CUDA in the notebook | — |

**Why Qwen3-4B fails.** Block 16 is where a few tokens jump from a norm of about 40 to about
6000. Those tokens dominate the mean squared velocity there, and bf16 changes the size of
their jump by 12%. The median token's velocity is unchanged (0.0918 vs 0.0919).

The threshold was fixed in advance and is not relaxed after the fact. Qwen3-8B is therefore
not in the Mac bf16 profile; it runs in float32 on Colab (`colab_7b`).

```bash
bash scripts/run_mps.sh prenorm-validate-dtype --config configs/mac_bf16_large.yaml
```

This command audits each proxy at both dtypes, runs it on the same 64 texts in float32 and
in bf16, and compares what the figures show against thresholds fixed in advance (see
`docs/measurement_protocol.md`, §8). The report goes to `dtype_reports/<proxy>_<dtype>_<device>_<time>/`.

`prenorm-run` refuses any bf16 model without a passing report for its proxy, with the same
dtype, device and torch/transformers versions.

**On the Mac, end to end** (about 72 GB to download, so use a fast network):

```bash
bash scripts/run_large_mac.sh            # SmolLM3-3B (float32) + the four 7-9B models (bf16), then plots
PUSH=1 bash scripts/run_large_mac.sh     # ... and commit + push the new runs
HF_HUB_DISABLE_XET=1 bash scripts/run_large_mac.sh   # if Hub transfers stall
```

The script ends with size-family comparisons (`prenorm-compare`), for example Qwen3
0.6B/1.7B/4B in float32 plus 8B in bf16. The legend marks the bf16 models.

To publish any runs: `bash scripts/publish_runs.sh runs/<RUN> ...`. It versions reports, CSVs
and figures (never the raw `token_norms.npz`), then commits and pushes.

### Google Colab (models too large for the Mac)

1. On the Mac, run `bash scripts/make_colab_bundle.sh`, which writes
   `dist/prenorm_probe_colab.zip`: the code, the configs and the hashed corpus.
2. Open [`notebooks/prenorm_colab.ipynb`](notebooks/prenorm_colab.ipynb) in Colab with an
   A100 80 GB or H100 runtime, then upload the zip.
3. The notebook installs the same pinned versions and runs `prenorm-check-env --device cuda`,
   `prenorm-download`, `prenorm-check-model`, `prenorm-run`, `prenorm-analyze --device cuda`
   and `prenorm-plot`. It then downloads the run directory without any weights.

How the CUDA profiles behave:

- `device: cuda` is selected only by the `colab_*` configs. Nothing chooses a device
  automatically, and there is no CPU fallback.
- TF32 is disabled, so matmuls and convolutions run in true float32. The manifests record
  the GPU and the TF32 flags.
- The model is placed with `device_map={"": "cuda"}` (one device, no offload), so 14B
  weights never need a full float32 copy in host RAM.
- On MPS the model is still built on the host and moved with `.to("mps")`. Transformers'
  threaded `device_map` loading ran concurrent bf16→float32 cast copies on MPS, and with
  torch 2.14 these hung.

### Depth statistics (`stat/`)

```bash
bash scripts/run_mps.sh prenorm-stat     # ~30 s; reads the saved per-token arrays, re-runs no model
```

[`stat/README.md`](stat/README.md) asks which functional form describes each per-layer curve
(norm, squared velocity, direction change, relative step) and how its parameters relate to
depth.

- **Form comparison.** Fifteen candidate forms (power law, exponential, logarithmic,
  stretched exponential, polynomial, two- and three-regime piecewise forms) are scored by R²,
  AICc, leave-one-layer-out error and extrapolation error.
- **Selected form.** Three exponential regimes: log y piecewise linear in t with two
  breakpoints. For the norm it reaches R² ≈ 0.998 with about 5% prediction error; a single
  power law reaches R² ≈ 0.79.
- **Regime parameters.** Per-model rates λ1–λ3 and breakpoints τ1, τ2, with bootstrap
  intervals over the 64 texts.
- **Within each model family.** All sizes share one three-phase shape on the relative-depth axis, and
  each size only adds its own level and amplitude. The test predicts a held-out size from the other
  sizes, and checks whether the phase boundaries sit at fixed fractions of the depth or at fixed
  layer numbers.
- **Universality in relative depth.** The test asks whether curves from different models coincide once
  the layer index is rescaled to s = t/L. A curve built from 19 models predicts the 20th, compared
  against aligning models by absolute layer number. It also checks which regime parameters are
  the same in relative depth.
- **Across models.** Their relation with the model's depth L, with Student t intervals.
- **Plain-language summary.** The top of `stat/README.md` explains all this, with the main relations
  written out as formulas.

### Collapse geometry (`collapse/`)

```bash
for c in ref_gpt2 ref_smollm2 ref_qwen2_5 ref_qwen3 ref_qwen3_5 recent_larger mac_bf16_large; do
  bash scripts/run_mps.sh prenorm-collapse --config configs/$c.yaml   # ~1 min per config, 7-9B a few min
done
bash scripts/run_mps.sh prenorm-collapse-report                       # figures + collapse/README.md
```

[`collapse/README.md`](collapse/README.md) studies the *directions* of the token vectors: how the
cloud of tokens is arranged, not only its median norm. It uses unit vectors only, with position 0
excluded. Every figure has a "How to read it" and a "What we see" section.

- **Per text.** The mean pairwise cosine and the effective number of directions (participation
  ratio of the centred cloud), shown for each of the 64 texts.
- **Per token.** The distribution of each token's cosine with the mean direction of its text.
- **Per sublayer.** The change of the mean cosine and of the effective number of directions across
  every attention (or Gated DeltaNet) sublayer and every MLP sublayer.
- **Across the corpus.** The neural-collapse ratio tr Σ_W / tr Σ_B for tokens grouped by the token
  itself and by the next token, against random groups, plus the class-mean geometry (NC2).
- **Examples.** Token-token cosine matrices and 2-D projections of one text at five depths.
- **Link with the norm phases.** Slopes of the geometry in each of the three norm phases of
  `stat/`.

`prenorm-collapse` uses the same loading, sites, corpus and MPS policy as `prenorm-run`. It computes
everything with matrix products on MPS (`eigh`/`svd` would fall back to the CPU and are not used).
It writes `runs/<ts>_collapse_<config>_<hex>/models/<org>__<name>/collapse.npz`.

### Backward pass (`backward/`)

```bash
bash scripts/run_mps.sh prenorm-backward --config configs/ref_gpt2.yaml        # seconds to ~2 min per model
bash scripts/run_mps.sh prenorm-backward --config configs/mac_bf16_large.yaml --validate-dtype   # bf16 gate
bash scripts/run_mps.sh prenorm-backward-report
```

[`backward/README.md`](backward/README.md) measures the gradient of the next-token loss with respect to
every token vector, g = ∂loss/∂x, at the same 2L+1 sites as the forward norms. It records per token:

- the size of the error signal ‖g‖;
- its component along the token's own vector;
- how much each sublayer amplifies and turns the gradient going backward;
- how ‖g‖ relates to ‖x‖.

The parameters are frozen and the gradient flows only to the activations. The loss is the summed
next-token cross-entropy of each text. bfloat16 models need a passing *backward* comparison on a float32
proxy, with thresholds fixed in `prenorm_probe.backward.THRESHOLDS`.

### Other kinds of text (`corpora/`)

```bash
prenorm-prepare-corpora                         # builds data/*_64.jsonl (+ provenance in *.meta.json)
bash scripts/run_all_experiments.sh             # forward, collapse and backward on every corpus (~hours)
prenorm-stat --corpus code --tables-only --out corpora/tables/code    # for each corpus
prenorm-corpora-report
```

Every measurement command accepts `--corpus <name>`. The names are `wikitext` (the reference),
`wikitext_fr`, `code`, `stories`, `instructions` and `shuffled` (WikiText with its words in random order, a
control). Text i of every corpus has the same number of characters as WikiText text i.
[`corpora/README.md`](corpora/README.md) checks, finding by finding, which results of the other pages hold on
every kind of text. `prenorm-stat` and the reports select runs by the corpus hash recorded in each
manifest, so runs on different texts are never mixed.

### Certainty and sampling distributions (`certainty/`)

```bash
.venv/bin/python -m prenorm_probe.certainty --all-local
.venv/bin/python -m prenorm_probe.certainty_report --run-dir runs/<CERTAINTY_RUN>
# A single profile, or another corpus:
.venv/bin/python -m prenorm_probe.certainty --config configs/ref_gpt2.yaml --corpus code
```

[`certainty/README.md`](certainty/README.md) follows the full-vocabulary next-token
distribution through every block boundary in all 20 locally runnable models. The
frozen final normalization and output head decode each intermediate residual state
(a logit lens), at temperature 1 without top-k or top-p filtering. The final boundary
is checked against the native model output on every sampled position.

The default samples eight prediction positions per text from the same 64 excerpts,
with a fixed seed and a 512-token context cap. Increase `--positions-per-text` for
denser measurements. Position 0 and the unlabelled last token are excluded. Norms
and distributions use exactly the same positions. Each model runs in a fresh process.

Figures include probability mass by token rank, entropy, top-token probability,
convergence to the final distribution, accuracy, and norm–certainty correlations
with layer and token effects removed. Each model also has its own readable six-panel
sheet. PNG and vector PDF versions, CSV tables, and text-bootstrap intervals are
provided. Intermediate logit-lens confidence is a diagnostic, not a calibrated
measure of knowledge; the report explains this and the cross-model confounds.

The report links certainty to the norm and to depth:

- **Overlay.** Accuracy of the lens and share of the norm growth, on the same relative-depth axis.
- **Norm phases.** The gain of accuracy and the change of entropy in each of the three norm phases of
  `stat/`.
- **Emergence depth.** The depth where the right token is found at half the final rate, and where the
  distribution is half-way to its final shape (JS divergence halved), against τ2/L.
- **Depth.** A test of whether this happens at a fixed fraction of the depth or at a fixed number of
  layers before the end.
- **Last block.** Its effect on confidence and accuracy.

Every number in `certainty/README.md` is computed from the run.

### Spread of the norms across tokens (`spread/`)

```bash
.venv/bin/prenorm-spread     # reads the saved per-token arrays; about a minute, no model run
```

The other pages follow the median token. [`spread/README.md`](spread/README.md) measures how different the
tokens are at each depth:

- **Variance.** The variance of log‖x‖ across tokens, with intervals from resampling texts. The logarithm makes
  the spread independent of the growth of the norm.
- **Bulk and tail.** The 90/10 percentile ratio, and the tokens above 10× the median ("massive activations"),
  identified by name.
- **Updates.** The same variance for the per-block update size, angle and relative step.
- **Sources.** How much of the spread comes from which token it is, from its position, and from its text.
- **Concentration.** Var/E² of ‖x‖, the variance relative to the squared mean, with and without the huge tokens,
  against 1/(2d) for random vectors.

### Does the norm curve depend on the prompt? (`prompts/`)

```bash
.venv/bin/prenorm-prompts    # reads the saved per-token arrays; about a minute, no model run
```

[`prompts/README.md`](prompts/README.md) treats each of the 64 WikiText excerpts as one prompt and computes its
median-norm curve as in `stat/`:

- **Chance level.** Prompts are compared with shuffled pseudo-prompts: tokens are reassigned between prompts,
  each prompt keeping its exact positions. Real prompts that differ more differ because of their content.
- **Curves.** How much the curves differ, with a permutation p-value at every depth. The same check is run with
  the mean norm.
- **Concentration.** Var/E² of the norms inside each prompt and between the prompts' mean norms, and whether
  the concentration inside a prompt depends on the prompt.
- **Phases.** The three-phase fit of `stat/`, applied prompt by prompt.
- **Kinds of text.** A comparison with the differences between the six kinds of text of `corpora/`.

### The huge tokens (`huge/`)

```bash
.venv/bin/prenorm-huge       # reads the saved per-token arrays and the tokenizers; about 15 s, no model run
```

[`huge/README.md`](huge/README.md) is a small statistical study of the tokens whose norm is more than 10× the
median (massive activations), position 0 included, with a comparison to the literature:

- **Census.** Which tokens are huge, persistent (most of the depth) or transient, at position 0 or later.
- **Depth.** Where they become huge and stop being huge, at every sublayer, and in absolute norm against the
  median token.
- **Sublayer.** Whether the attention or the MLP makes the jump.
- **Tokens.** Which later tokens become huge, and whether first occurrences are favoured.
- **Constancy.** How much the huge first token's norm varies across texts.
- **Corpora.** The same counts on the six corpora of `corpora/`.

### How much does each layer change the residual? (`contributions/`)

```bash
.venv/bin/prenorm-contributions   # reads the saved per-token arrays; about 15 s, no model run
```

[`contributions/README.md`](contributions/README.md) reproduces Figure 2 of Csordás, Manning and Potts, "Do
Language Models Use Their Depth Efficiently?" (NeurIPS 2025) on the 20 models:

- **(a) Relative contribution.** ‖a_l‖/‖h_l‖, ‖m_l‖/‖h_l + a_l‖ and ‖a_l + m_l‖/‖h_l‖ per block, mean over tokens.
- **(b) Cosine.** Between each sublayer output and the residual it is added to (erasing below 0, strengthening
  above 0), computed from the saved norms.
- **Phase change.** Where the cosine changes level, compared with τ2/L, the start of the late norm growth in
  `stat/`.

### Trained against untrained networks (`untrained/`)

```bash
.venv/bin/prenorm-run --config configs/untrained.yaml   # 13 architectures with random weights; about 5 minutes
.venv/bin/prenorm-untrained                             # comparison; about 2.5 minutes, no model run
.venv/bin/prenorm-untrained-pages                       # every norm figure, trained and untrained; a few minutes, no model run
```

[`untrained/README.md`](untrained/README.md) builds every architecture of at most 2B parameters with random weights
(Transformers' default initialisation for its class, seed 0), measures it exactly like the checkpoint, and compares
the norm statistics of `stat/`, `contributions/`, `spread/`, `huge/` and `prompts/`:

- **Growth law.** A random walk (‖x_t‖² linear in t) at initialisation, exponential phases after training.
- **Updates.** Orthogonal to the residual at initialisation; aligned with it after training.
- **Tokens and prompts.** Concentration of the norms across tokens, huge tokens, and the prompt effect, with and
  without training.
- **Every figure, redrawn.** `untrained/stat/`, `contributions/`, `spread/`, `huge/` and `prompts/` show each
  figure of that page twice, trained and untrained, drawn by the page's own code with shared axis ranges.

Untrained runs are tagged `"init": {"weights": "random"}` in their manifests and ignored by every other page.

### Why does the norm grow? (`growth/`)

```bash
.venv/bin/prenorm-growth             # reads the saved per-token arrays; about 10 s, no model run
.venv/bin/prenorm-growth --measure   # first rebuilds networks with constant parameters (models up to 1B by default)
```

[`growth/README.md`](growth/README.md) compares three laws dr/dt = c r^γ for the median norm r_t = ‖x_t‖:
a random walk (γ = −1), a constant amplitude x_(t+1) = x_t (1 + λ/‖x_t‖), which grows linearly (γ = 0), and
exponential growth (γ = 1). Three kinds of networks are compared:

- **Untrained networks:** one random walk. The three phases of `stat/` are chords of this one curve.
- **Constant parameters:** one block of a checkpoint applied L times, which grows linearly with an update along
  the token.
- **Trained checkpoints:** neither law. γ > 0: the growth per layer increases with the norm.

`--measure` stops when free memory runs low (`--min-free-memory`), and skips the checkpoints already measured.

### Running the models locally (`prenorm-inference`)

```bash
.venv/bin/prenorm-inference --list                        # the locked models, their size, whether they are here
.venv/bin/prenorm-inference qwen3-1.7b --prompt "The theory of relativity"
.venv/bin/prenorm-inference gpt2                          # interactive: one prompt per line, :q to quit
.venv/bin/prenorm-inference --ui                          # a small page in the browser: model, prompt, settings
```

`src/prenorm_probe/inference.py` generates text with the checkpoints of `models.lock.json`:

- **Weights.** Read from the locked snapshots, without remote code. On another machine (Windows, for example) it
  looks for the same revision in the local Hugging Face cache; `--download` fetches it if missing.
- **Device and precision.** CUDA, MPS or the CPU, chosen automatically. bfloat16 on a GPU, float32 on the CPU.
- **Sampling.** `--temperature 0` for greedy decoding, `--seed` for reproducible samples.
- **Memory.** It refuses to load a model larger than about 80% of the free memory unless `--force` is given.
- **Page (`--ui`).** Served by the standard library on 127.0.0.1 only. It has a model menu with sizes, the
  settings, Generate and Stop, the text streamed as it is written, and a "Question → answer" switch that sends
  "Question: … Answer:" so that a base model answers.

All the checkpoints are base models: they continue a text rather than answer a question.

### Rank profiles of the next-token distribution (`logit_ranks/`)

```bash
.venv/bin/prenorm-logit-ranks --all-local --max-params 2.1   # the 13 models up to 2B (~12 min, <= ~8 GB)
.venv/bin/prenorm-logit-ranks-report
```

[`logit_ranks/README.md`](logit_ranks/README.md) sorts the next-token distribution at every block boundary
and plots it against rank in log-log. Logits are defined only up to a constant, so the sorted logits minus their
logsumexp, i.e. log p, are what is plotted. It then fits p ∝ rank^(−s) over ranks 1–1000 and follows the slope
s, the intercept and the R² along the depth.

Two readings of each vector are compared:

- **with the final norm** (the logit lens);
- **directly by the output embedding,** where the length of the vector acts as an inverse temperature.

Only the 13 models up to 2B parameters were run; `--all-local` without `--max-params` adds the others.

### Embedding vectors (`embeddings/`)

```bash
.venv/bin/prenorm-embeddings     # reads the weights only: all 20 models in ~3 min, < 3 GB
```

[`embeddings/README.md`](embeddings/README.md) looks at every row of the input embedding matrix (and of the
output embedding when it is a separate matrix), read directly from the safetensors files. For each model it
reports:

- **Norms:** the norm of every token's vector and how spread out these norms are.
- **Isotropy:** the mean cosine between tokens and the spectrum of the cloud (effective number of directions,
  share of the top direction), compared with an isotropic cloud of the same size.

`prenorm-embedding-tokens` then identifies the tokens with small norms, using only the saved norms and the
tokenizers. It sorts every token into a category (special, byte, writing system, code-like…) and tests whether
the tokenizer can produce it at all. The results are in [`embeddings/small_norms.md`](embeddings/small_norms.md).

`prenorm-language-exposure` asks whether these norms reflect how much each language was trained. It uses about
12 MB of OPUS-100 parallel text in 28 languages and the tokenizers only, no model. It measures:

- the tokens needed per sentence relative to English, i.e. compute per unit of content;
- whether a token's norm grows with its frequency within its language;
- the norm gap of each language with English, compared with the model cards.

The results are in [`embeddings/language_exposure.md`](embeddings/language_exposure.md).

## Outputs

Each invocation creates `runs/<timestamp>_<name>_<hex>/`. Directories are never reused or
overwritten. The run contains `run_manifest.json`, a run-level `run_report.md`
(final/initial amplification and first numerical failures), and
`figures/cross_model_rms.{png,pdf}`.

Each model has its own `models/<org>__<name>/` directory:

| File | Content |
| --- | --- |
| `manifest.json` | provenance: resolved config, model SHA, tokenizer settings, corpus hash and selected rows, package versions, code state, hardware, loading diagnostics, device audit, hook audit, numerical status, timings, MPS memory, status |
| `sites.json` | ordered sites with module paths and classes, layer, norm kind and eps, scale parameterization, block type, excluded internal norms |
| `samples.jsonl` | sample ids, source rows, token counts, truncation, first/last token identities |
| `token_norms.npz` | `l2[site, token]`, `activation_nonfinite_count[site, token]`, `dx2_step[site−1, token]`, `dx2_block[block, token]` (squared finite-difference velocities), `du2_step`, `du2_block` (same for unit directions), `sample_index`, `position`, `input_ids`, `is_special` (no pickles) |
| `direction_summary.csv`, `direction_hist.npz` | per-layer change of each token's unit direction ‖x̂_(ℓ+1) − x̂_ℓ‖, x̂ = x/‖x‖: quantiles, angle, update components, per-layer distribution |
| `norm_evolution_inputs.csv`, `norm_evolution_steps.csv`, `norm_hist.npz` | token norm ‖x_ℓ‖ at each block input (distribution, position 0 apart), per-block log growth, radial vs angular split of the squared velocity |
| `velocity_summary.csv` | mean squared token velocity along depth per block step and per update, absolute (/d) and relative, with and without position 0 |
| `summary.csv` | per site and group (`all_nonpad`, `non_special`): counts, L2/RMS statistics, mean squared RMS, amplification median/p95 |
| `position_summary.csv` | per site and position: mean/median RMS and L2, samples present |
| `trajectories.npz`, `analysis.json` | seeded trajectory subset; descriptive findings |
| `report.md` | measured findings, checks, caveats, figure links |
| `figures/` | `rms_vs_depth`, `l2_vs_depth`, `amplification`, `position_heatmap`, `trajectories`, `norm_evolution`, `velocity`, `direction` (PNG + PDF); run level adds `cross_model_norm_growth`, `cross_model_velocity[_excl_pos0]`, `cross_model_direction` |

A partially completed model has status `running`, `failed` or `incomplete`. Analysis and
plotting skip it by default.

To use your own corpus, write a JSONL file of `{"id": ..., "text": ...}` records, then
point a config's `corpus.path` at it with `corpus.source: local`. No code changes are
needed.

## Tested hardware and environment

The table below was validated on 2026-09-25.

| | |
| --- | --- |
| Machine | Apple M4, 32 GB unified memory (MPS recommended max ≈ 22.9 GB) |
| OS | macOS 15.7.7 (24G720) |
| Python | CPython 3.12.14 arm64 (uv-managed standalone build) |
| Key packages | torch 2.14.0, transformers 5.17.0, huggingface_hub 1.33.0, tokenizers 0.23.2, datasets 5.0.1, numpy 2.5.3, matplotlib 3.11.2 |
| Dtype keyword | `dtype` (Transformers 5.x; `torch_dtype` is deprecated) |

Validated on this Mac (2026-10-02; float32 on MPS, 64 WikiText-2 samples, `prenorm-check-model` supported for every model, numerical status valid for every run):

| Family | Models run | Run directory |
| --- | --- | --- |
| GPT-2 | gpt2, -medium, -large, -xl | `runs/20261002-180817_ref_gpt2_2eedfe` |
| SmolLM2 | 135M, 360M, 1.7B | `runs/20261002-181031_ref_smollm2_de5a7d` |
| Qwen2.5 | 0.5B, 1.5B, 3B | `runs/20261002-181241_ref_qwen2_5_c97ec6` |
| Qwen3 | 0.6B, 1.7B, 4B-Base (4B: ~16.6 GB on MPS) | `runs/20261002-184102_ref_qwen3_6ee6e3` |
| Qwen3.5 (hybrid) | 0.8B, 2B, 4B-Base (4B: ~17.6 GB on MPS) | `runs/20261002-184835_ref_qwen3_5_451a9c` |

Also added on the Mac (2026-10-22):

- every run listed above was re-analysed with the norm-evolution figures;
- float32-vs-bf16 validation reports for 4 proxies are in `dtype_reports/`.

Larger models run on the Mac (2026-10-22, with `scripts/run_large_mac.sh`). Every run passed
its audit and has valid numerics.

| Model | Dtype | MPS memory | Run directory |
| --- | --- | --- | --- |
| SmolLM3-3B-Base | float32 | 12.9 GB | `runs/20261022-110812_recent_larger_380a43` (with Qwen3-1.7B) |
| Qwen2.5-7B | bfloat16 (proxy Qwen2.5-3B passed) | 16.2 GB | `runs/20261022-111535_mac_bf16_large_f391de` |
| Mistral-7B-v0.3 | bfloat16 (proxy SmolLM2-1.7B passed) | 15.1 GB | same run |
| Qwen3.5-9B-Base | bfloat16 (proxy Qwen3.5-4B passed) | 18.1 GB | same run |

Size-family comparisons that include the bf16 models:

- Qwen2.5 0.5B → 7B: `runs/compare_qwen2_5_20261022-112043`
- Qwen3.5 0.8B → 9B: `runs/compare_qwen3_5_20261022-112043`

Status of the remaining models:

- **Qwen3-8B-Base:** not run on the Mac, because its proxy failed the bf16 gate. It runs in
  float32 on Colab (`colab_7b`).
- **`colab_7b`, `colab_14b` and `colab_bf16_xl`:** implemented, but not executed here (no
  CUDA GPU on the Mac).

## Interpretation and limitations

- All results are measurements of a finite checkpoint over its actual layers. A growing
  curve is **not** evidence of divergence as depth tends to infinity. Studying that would
  need a defined family of models of increasing depth.
- Mean growth, the monotonicity of individual trajectories, and isolated maxima are
  reported separately. A stable median does not exclude rare large activations, such as
  the first-token spikes visible in these models.
- The p05–p95 bands are token distributions, not confidence intervals.
- Cross-model differences are descriptive: width, training, tokenizer and architecture
  change together. RMS removes only the elementary √d factor.
- Token positions from different tokenizers are not matched tokens.
- Checkpoints stored in bf16 are upcast to float32 when loaded. That does not restore
  precision that was never saved. Lower-precision execution is disabled until it has been
  validated against float32 on the target Mac.
- The corpus is 64 WikiText-2 test excerpts. It is a reproducible first measurement, not a
  sample of "language".
- Follow-up proposals in `PRENORM_HOOKS_EXPLAINED.md` beyond the experiments
  documented above (for example checkpoints across training) remain future work.
