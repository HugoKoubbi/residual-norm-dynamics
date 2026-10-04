# What the experiment measures, and how hooks expose it

For Hugo Koubbi — 25 September 2026.

The companion `PRENORM_EXPERIMENT_AGENT_BRIEF.md` is the specification to give your coding agents. This file explains the choices, gives a small hook example, and proposes follow-up experiments for you to select. No model experiment has been executed as part of preparing these documents.

## The quantity you want is accessible

At a given layer, the representation of token `t` is a vector in a hidden space:

\[
x_{\ell,t}\in\mathbb R^d.
\]

Your first observable is its Euclidean norm, measured **before normalization**:

\[
n_{\ell,t}=\|x_{\ell,t}\|_2.
\]

In a forward pass, the model typically stores all these vectors as one tensor with shape `[batch, tokens, hidden_dimension]`. Taking the norm over the last axis gives `[batch, tokens]`: one number for each token. Taking a norm over the entire tensor would combine different tokens and would also change mechanically with sequence length.

For models with different widths, also use

\[
r_{\ell,t}=\frac{\|x_{\ell,t}\|_2}{\sqrt d}
=\sqrt{\frac1d\sum_{j=1}^d x_{\ell,t,j}^2}.
\]

This is the RMS of the coordinates. If coordinates have a comparable scale, raw L2 norm naturally grows like the square root of the width. RMS removes this elementary factor. It does not remove differences caused by training or parameterization.

The baseline follows the **same input token at the same position across depth**, with pretrained weights fixed. It does not follow an evolving training trajectory. “Tokens diverge” is interpreted here as radial growth of their hidden vectors; separation between different tokens is a distinct, geometric question.

## Why pre-normalization does not settle the question

For a conventional sequential pre-normalized block, the computation is

\[
u_\ell=x_\ell+A_\ell(N_{\ell,1}(x_\ell)),
\qquad
x_{\ell+1}=u_\ell+M_\ell(N_{\ell,2}(u_\ell)).
\]

The normalization is inside each residual branch. The vector carried by the skip connection remains unnormalized. Consequently, a normalized attention input can coexist with a large residual-stream vector.

For a single residual step, write `x_next = x + delta`. The identity

\[
\|x+\delta\|^2-\|x\|^2
=2\langle x,\delta\rangle+\|\delta\|^2
\]

shows why normalization alone does not answer your question. Even increments of bounded size can accumulate. Their alignment with the current residual also matters. A sequence of approximately decorrelated increments could have a different growth profile from increments that repeatedly align; these are possible explanations to test, not conclusions assumed by the experiment.

You therefore want three kinds of observations:

| Observation | What has happened just before it? |
| --- | --- |
| Before the first norm in block `ell` | All earlier residual blocks |
| Before the second norm in block `ell` | This block's attention update has been added |
| Before the final norm | The last block's MLP update has been added |

With `L` such blocks there are `2L+1` sites. Observing only the first norm in each block would miss the final MLP update, unless you also observe the input to the final norm.

The sequential structure above is visible in the official [GPT-2](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py), [Llama](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py), and [Qwen3](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py) implementations. It should be checked for each model family rather than inferred from a module's name.

## LayerNorm and RMSNorm answer related questions

Ignoring implementation-specific casting, LayerNorm has the form

\[
\operatorname{LN}(x)
=\gamma\odot\frac{x-\bar x\mathbf1}
{\sqrt{d^{-1}\|x-\bar x\mathbf1\|^2+\varepsilon}}
+\beta,
\qquad
\bar x=d^{-1}\sum_jx_j.
\]

RMSNorm instead has the form

\[
\operatorname{RMSNorm}(x)
=\gamma\odot\frac{x}
{\sqrt{d^{-1}\|x\|^2+\varepsilon}}.
\]

LayerNorm removes the coordinate mean; RMSNorm does not. Both can obscure the incoming radial scale. Learned gains, biases where present, and epsilon also mean that the output norm is not literally a universal constant or always one.

In the selected models, GPT-2 uses LayerNorm, while SmolLM2, Qwen2.5, Qwen3, and SmolLM3 use RMSNorm. Qwen3.5 uses an RMSNorm variant whose effective scale is parameterized as `1 + weight`. None of these distinctions changes the definition of the **incoming** raw norm. They matter when interpreting what the normalization removes and comparing model families. The exact classes and epsilon are recorded by the agent brief.

## What a hook does

A PyTorch module is normally called as `module(x)`. PyTorch runs registered callbacks around the module's forward computation. A hook lets you observe an intermediate tensor without editing the pretrained architecture.

| Hook | When it runs | Useful observation |
| --- | --- | --- |
| Forward pre-hook | Immediately before that module's forward | The norm module's incoming residual vector |
| Forward hook | After that module's forward | Its output, and also its original inputs if needed |

We use a **forward pre-hook** because it identifies the requested side of normalization directly. A standard forward hook could also read the input arguments; hooks do not force you to measure outputs. A backward hook is unnecessary for this inference experiment. See [PyTorch's hook API](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_pre_hook).

The observer returns `None`, leaving the original arguments unchanged. It computes a new scalar array without modifying the activation. Registering it returns a handle; `handle.remove()` disconnects it. `with_kwargs=True` makes keyword arguments available as well as positional ones. Call modules normally: calling a particular module's `.forward(...)` directly bypasses that module's hook dispatch.

`output_hidden_states=True` can be useful for coarse inspection, but it is not a universal list of the exact pre-normalization inputs. The placement of stored states is model dependent, the second norm inside a block is not generally a separate entry, and the final returned state may already be normalized. Hooking the actual norm input avoids that ambiguity and permits immediate reduction to scalars. The [Transformers output documentation](https://huggingface.co/docs/transformers/main_classes/output) describes these output structures.

## A small concrete example

This illustrative function measures all the requested sites in an already-loaded GPT-2 causal-LM wrapper. It assumes the model and input tensors have been placed on MPS. It is a readable illustration, not the complete repository: the agent brief additionally requires diagnostics, device auditing, provenance, serialization, and numerical tests.

```python
import torch


def make_norm_hook(site_name, records):
    def observe(module, args, kwargs):
        if args:
            x = args[0]
        else:
            x = kwargs.get("hidden_states", kwargs.get("input"))
        if not isinstance(x, torch.Tensor) or x.ndim != 3:
            raise RuntimeError(f"Unexpected input at {site_name}")
        if x.device.type != "mps":
            raise RuntimeError(f"Non-MPS activation at {site_name}")
        if site_name in records:
            raise RuntimeError(f"Repeated site: {site_name}")

        # The reduction stays on MPS and produces [batch, tokens].
        xf = x.detach().to(dtype=torch.float32)
        records[site_name] = xf.square().sum(dim=-1).sqrt()
        return None

    return observe


@torch.inference_mode()
def measure_gpt2_example(model, input_ids, attention_mask):
    model.eval()
    sites = []
    for ell, block in enumerate(model.transformer.h):
        sites.append((f"pre_attn.{ell}", block.ln_1))
        sites.append((f"pre_mlp.{ell}", block.ln_2))
    sites.append(("pre_final", model.transformer.ln_f))

    records, handles = {}, []
    try:
        for name, module in sites:
            handles.append(module.register_forward_pre_hook(
                make_norm_hook(name, records), with_kwargs=True
            ))
        output = model.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=False,
            output_attentions=False,
            return_dict=True,
        )
        del output
        names = [name for name, _ in sites]
        norms_mps = torch.stack([records[name] for name in names])
        # One shared token axis, with padding removed on MPS.
        valid = attention_mask.to(dtype=torch.bool)
        norms_mps = norms_mps[:, valid]
    finally:
        for handle in handles:
            handle.remove()

    # Only scalar results are copied for storage/display.
    return names, norms_mps.cpu()
```

`make_norm_hook` gives each callback its own site name. Otherwise, a careless closure inside a Python loop can cause every hook to use the last loop index. The `records` dictionary contains scalar arrays, so it does not retain all of the hidden vectors.

The cast to float32 happens on MPS, before squaring. This avoids performing the measurement reduction in float16 if the forward eventually uses a lower precision. It cannot repair an activation that already overflowed during the model's forward; that is why the full implementation counts nonfinite activations separately.

`model.eval()` disables training behavior such as dropout. `inference_mode()` avoids building a gradient graph. These are distinct operations. Calling `model.transformer(...)` runs GPT-2's actual backbone, including the final norm, and avoids computing the large logits tensor. The pre-hook has already recorded the final norm's input when that norm executes.

The returned matrix has shape `[sites, number_of_nonpadding_tokens]`. For example, GPT-2 has 25 sites. The full repository saves sample IDs and positions alongside this common token axis; that alignment is what lets you reconstruct each token's trajectory through depth.

Hook work can slow a forward pass through extra operations and memory traffic. We therefore test that the final backbone output agrees with an uninstrumented run, and we avoid copying arrays to the CPU at every layer. The observations should leave the numerical forward unchanged within the chosen tolerance.

## Recent models and the MPS constraint

The default run includes **Qwen3-0.6B-Base** alongside GPT-2, SmolLM2-135M and Qwen2.5-0.5B. Larger configurations include **Qwen3-1.7B-Base** and **SmolLM3-3B-Base**. Qwen3 has extra norms on queries and keys inside attention; those are excluded because they do not receive the full residual-stream vector. Its model card and source are linked in the agent brief.

The 2026 addition is **Qwen3.5-0.8B-Base**, with a 2B configuration as a further size option. Its layers mix Gated DeltaNet with full attention. The residual-stream question still makes sense, but the first site is labeled `pre_mixer` and each layer's type is retained. The [official usage documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5) describes a native PyTorch reference path when specialized kernels are absent. That is a candidate for MPS execution, not evidence that every operation is supported on your installed stack. Its profile must pass a short native MPS forward before the corpus experiment runs.

For the dense models, ordinary PyTorch operations and modest parameter counts make MPS a reasonable target. Actual support and memory fit still depend on the Mac, macOS, package versions, dtype and context length. The brief therefore requires a tested environment and explicit compatibility results. It uses float32 and batch size one first, with no automatic CPU fallback.

Tokenization and saving plots are host tasks; model execution and numerical measurements are MPS tasks. Copying the resulting scalar norms for writing a file is normal and does not imply that the model ran on CPU. Your agents should fail clearly if MPS is unavailable rather than quietly change the experimental device. The [PyTorch MPS guide](https://docs.pytorch.org/docs/stable/notes/mps.html) and [fallback setting](https://docs.pytorch.org/docs/stable/mps_environment_variables.html) support those checks.

## What the first results can tell you

Useful statements would be “median RMS increases by a factor of five between the first and final sites,” “growth is mainly in the upper tail,” or “a specific position has much larger norms.” These require no extrapolation beyond the observed model. The numbers in that sentence are an example, not a prediction.

An increasing mean alone does not imply that each token grows monotonically. A stable median does not exclude rare large activations. A large maximum can reflect a single token or a larger sample count. That is why the brief retains individual values, quantiles, position heatmaps, and each token's final/initial ratio.

Even a clean increasing curve in a 28-layer checkpoint does not prove divergence as `L` tends to infinity. Increasing `L` would require a specified family of models and scaling conventions. Comparing two differently trained checkpoints is informative, but it does not automatically define that asymptotic family. Large residual norms also do not imply numerical instability, poor language-model performance, or separation between token directions.

## Follow-up ideas for you to decide

These are proposals, not instructions to implement them in the first version.

**1. Measure update sizes and radial alignment.** This is my first choice because it can explain a growth curve. For each residual addition, record

\[
\|\delta\|,\qquad
\frac{\|\delta\|}{\|x\|},\qquad
\frac{\langle x,\delta\rangle}{\|x\|\,\|\delta\|},
\]

with zero-norm cases treated explicitly. The exact energy identity above separates the contribution from update size and alignment. A growing residual with shrinking relative updates would support a different mechanism from growth caused by increasingly large updates. For the supported sequential blocks, updates can be obtained from differences of adjacent residual states. This needs temporary access to vectors, which the scalar-only baseline deliberately does not retain.

**2. Separate coordinate mean from centered fluctuations.** Especially for LayerNorm models, use

\[
\frac1d\|x\|^2
=\bar x^2+\frac1d\|x-\bar x\mathbf1\|^2.
\]

A large raw norm can partly come from a coordinate-mean component that LayerNorm removes. Two extra scalars per token would distinguish this from growth of centered fluctuations. This is inexpensive and directly helps interpretation.

**3. Compare initialization and training checkpoints in one architecture.** An independently initialized model gives a first indication of which patterns require learned weights. Actual checkpoints from the same training run provide a cleaner account of when growth appears. A fresh random initialization is not the exact initialization of a downloaded pretrained model, and should be labeled accordingly. Keep architecture, inputs, inference precision and normalization definitions fixed.

**4. Test dependence on context and input type.** Compare natural prose, code, repeated text, and different context lengths using controlled samples. For a causal model with fixed position IDs, simply appending tokens does not change the earlier tokens' accessible context, so their existing states should agree up to numerical tolerance. To study increasing context for a target token, vary its preceding context and document the accompanying positional change. This tests whether the observed growth is broad or tied to particular input conditions.

If your intended meaning of “divergence” also includes tokens moving apart from each other, a separate extension would measure pairwise distances or cosine similarities. Norms alone cannot establish that: two vectors can both grow while their normalized directions become increasingly aligned.
