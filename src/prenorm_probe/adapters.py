"""Explicit, family-specific measurement sites and backbone mapping.

Nothing here searches for modules by class or name pattern. Each supported
family maps to exact module paths, which were checked against the installed
Transformers implementation (sequential pre-norm residual blocks). Anything
else raises ``UnsupportedArchitectureError``.

Site semantics for block ``ell`` (see docs/measurement_protocol.md):

* ``pre_attn`` (``pre_mixer`` for the Qwen3.5 hybrid): input ``x_ell`` of the
  block's first norm;
* ``pre_mlp``: ``u_ell = x_ell + mixer(...)``, input of the second norm
  (``post_attention_layernorm`` is a *pre-MLP* norm despite its name);
* ``pre_final``: ``x_L``, input of the final norm, ``layer = L``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
from torch import nn


class UnsupportedArchitectureError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    family: str
    norm_kind: str
    num_layers: int
    width: int
    profile: str
    loader: str  # "causal_lm" or "qwen3_5_text"
    training_stage: str = "base (pretrained, not post-trained)"
    hybrid: bool = False
    notes: str = ""


REGISTRY: dict[str, ModelSpec] = {
    spec.model_id: spec
    for spec in [
        ModelSpec("openai-community/gpt2", "gpt2", "LayerNorm", 12, 768, "baseline", "causal_lm",
                  notes="Standard pre-LayerNorm reference"),
        ModelSpec("HuggingFaceTB/SmolLM2-135M", "llama", "RMSNorm", 30, 576, "baseline", "causal_lm",
                  notes="Llama architecture"),
        ModelSpec("Qwen/Qwen2.5-0.5B", "qwen2", "RMSNorm", 24, 896, "baseline", "causal_lm"),
        ModelSpec("Qwen/Qwen3-0.6B-Base", "qwen3", "RMSNorm", 28, 1024, "baseline", "causal_lm",
                  notes="Q/K norms inside attention are excluded"),
        ModelSpec("Qwen/Qwen3-1.7B-Base", "qwen3", "RMSNorm", 28, 2048, "recent_larger", "causal_lm",
                  notes="Q/K norms inside attention are excluded"),
        ModelSpec("HuggingFaceTB/SmolLM3-3B-Base", "smollm3", "RMSNorm", 36, 2048, "recent_larger", "causal_lm"),
        ModelSpec("Qwen/Qwen3.5-0.8B-Base", "qwen3_5", "RMSNorm (1 + weight)", 24, 1024, "recent_hybrid",
                  "qwen3_5_text", hybrid=True,
                  notes="Gated DeltaNet / full-attention hybrid; multimodal checkpoint, text backbone only"),
        ModelSpec("Qwen/Qwen3.5-2B-Base", "qwen3_5", "RMSNorm (1 + weight)", 24, 2048, "recent_hybrid_larger",
                  "qwen3_5_text", hybrid=True,
                  notes="Gated DeltaNet / full-attention hybrid; multimodal checkpoint, text backbone only"),
        # ---- reference size families (same adapters), runnable on a 32 GB Mac in float32 ----
        ModelSpec("openai-community/gpt2-medium", "gpt2", "LayerNorm", 24, 1024, "ref_gpt2", "causal_lm"),
        ModelSpec("openai-community/gpt2-large", "gpt2", "LayerNorm", 36, 1280, "ref_gpt2", "causal_lm"),
        ModelSpec("openai-community/gpt2-xl", "gpt2", "LayerNorm", 48, 1600, "ref_gpt2", "causal_lm"),
        ModelSpec("HuggingFaceTB/SmolLM2-360M", "llama", "RMSNorm", 32, 960, "ref_smollm2", "causal_lm"),
        ModelSpec("HuggingFaceTB/SmolLM2-1.7B", "llama", "RMSNorm", 24, 2048, "ref_smollm2", "causal_lm"),
        ModelSpec("Qwen/Qwen2.5-1.5B", "qwen2", "RMSNorm", 28, 1536, "ref_qwen2_5", "causal_lm"),
        ModelSpec("Qwen/Qwen2.5-3B", "qwen2", "RMSNorm", 36, 2048, "ref_qwen2_5", "causal_lm"),
        ModelSpec("Qwen/Qwen3-4B-Base", "qwen3", "RMSNorm", 36, 2560, "ref_qwen3", "causal_lm",
                  notes="Q/K norms inside attention are excluded"),
        ModelSpec("Qwen/Qwen3.5-4B-Base", "qwen3_5", "RMSNorm (1 + weight)", 32, 2560, "ref_qwen3_5",
                  "qwen3_5_text", hybrid=True,
                  notes="Gated DeltaNet / full-attention hybrid; multimodal checkpoint, text backbone only"),
        # ---- larger references: Google Colab (CUDA, float32 needs an 80 GB GPU) ----
        ModelSpec("Qwen/Qwen2.5-7B", "qwen2", "RMSNorm", 28, 3584, "colab_7b", "causal_lm"),
        ModelSpec("Qwen/Qwen3-8B-Base", "qwen3", "RMSNorm", 36, 4096, "colab_7b", "causal_lm",
                  notes="Q/K norms inside attention are excluded"),
        ModelSpec("mistralai/Mistral-7B-v0.3", "mistral", "RMSNorm", 32, 4096, "colab_7b", "causal_lm"),
        ModelSpec("Qwen/Qwen3.5-9B-Base", "qwen3_5", "RMSNorm (1 + weight)", 32, 4096, "colab_7b",
                  "qwen3_5_text", hybrid=True,
                  notes="Gated DeltaNet / full-attention hybrid; multimodal checkpoint, text backbone only"),
        ModelSpec("Qwen/Qwen2.5-14B", "qwen2", "RMSNorm", 48, 5120, "colab_14b", "causal_lm"),
        ModelSpec("Qwen/Qwen3-14B-Base", "qwen3", "RMSNorm", 40, 5120, "colab_14b", "causal_lm",
                  notes="Q/K norms inside attention are excluded"),
        # ---- 24-32B: Colab, bfloat16 (validated against float32 on a same-family proxy) ----
        ModelSpec("Qwen/Qwen2.5-32B", "qwen2", "RMSNorm", 64, 5120, "colab_bf16_xl", "causal_lm"),
        ModelSpec("mistralai/Mistral-Small-24B-Base-2501", "mistral", "RMSNorm", 40, 5120, "colab_bf16_xl",
                  "causal_lm"),
    ]
}

# model_type -> (family, accepted wrapper classes)
_DENSE_FAMILIES = {
    "gpt2": ("gpt2", {"GPT2LMHeadModel"}),
    "llama": ("llama", {"LlamaForCausalLM"}),
    "qwen2": ("qwen2", {"Qwen2ForCausalLM"}),
    "qwen3": ("qwen3", {"Qwen3ForCausalLM"}),
    "smollm3": ("smollm3", {"SmolLM3ForCausalLM"}),
    "mistral": ("mistral", {"MistralForCausalLM"}),
}
_HYBRID_WRAPPERS = {"Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration"}

# Expected norm classes per family, so a changed implementation fails loudly.
_NORM_CLASSES = {
    "gpt2": {"LayerNorm"},
    "llama": {"LlamaRMSNorm"},
    "qwen2": {"Qwen2RMSNorm"},
    "qwen3": {"Qwen3RMSNorm"},
    "smollm3": {"SmolLM3RMSNorm"},
    "mistral": {"MistralRMSNorm"},
    "qwen3_5": {"Qwen3_5RMSNorm"},
}

# Scale parameterization of the norm, i.e. the effective multiplicative gain.
_SCALE_PARAMETERIZATION = {
    "gpt2": "gamma = weight, plus additive bias; mean-centred (LayerNorm)",
    "llama": "gamma = weight (RMSNorm, no bias, no centring)",
    "qwen2": "gamma = weight (RMSNorm, no bias, no centring)",
    "qwen3": "gamma = weight (RMSNorm, no bias, no centring)",
    "smollm3": "gamma = weight (RMSNorm, no bias, no centring)",
    "mistral": "gamma = weight (RMSNorm, no bias, no centring)",
    "qwen3_5": "gamma = 1 + weight (stored weight is an offset from 1; RMSNorm, no bias)",
}


@dataclass
class Site:
    index: int
    site_id: str
    site_type: str  # pre_attn | pre_mixer | pre_mlp | pre_final
    layer: int
    module_path: str
    module_class: str
    norm_kind: str
    eps: float | None
    scale_parameterization: str
    block_type: str | None = None  # hybrid only: linear_attention | full_attention
    effective_gain_mean: float | None = None
    module: nn.Module | None = field(default=None, repr=False, compare=False)

    def to_json(self) -> dict:
        d = asdict(self)
        d.pop("module")
        return d


@dataclass
class SiteMap:
    family: str
    backbone: nn.Module = field(repr=False)
    backbone_path: str
    backbone_class: str
    wrapper_class: str
    num_layers: int
    width: int
    norm_kind: str
    sites: list[Site]
    hybrid: bool = False
    block_types: list[str] | None = None
    layers: nn.ModuleList | None = field(default=None, repr=False)

    @property
    def first_site_type(self) -> str:
        return self.sites[0].site_type

    def to_json(self) -> dict:
        return {
            "family": self.family,
            "backbone_path": self.backbone_path,
            "backbone_class": self.backbone_class,
            "wrapper_class": self.wrapper_class,
            "num_layers": self.num_layers,
            "width": self.width,
            "norm_kind": self.norm_kind,
            "hybrid": self.hybrid,
            "block_types": self.block_types,
            "num_sites": len(self.sites),
            "site_order": [s.site_id for s in self.sites],
            "sites": [s.to_json() for s in self.sites],
        }


def _eps(module: nn.Module) -> float | None:
    for attr in ("eps", "variance_epsilon"):
        if hasattr(module, attr):
            return float(getattr(module, attr))
    return None


def _effective_gain_mean(module: nn.Module, family: str) -> float | None:
    weight = getattr(module, "weight", None)
    if weight is None:
        return None
    with torch.no_grad():
        w = weight.detach().to(torch.float32)
        gain = (1.0 + w) if family == "qwen3_5" else w
        return float(gain.mean())  # setup-time only, never inside a hook


def _text_config(model: nn.Module):
    cfg = model.config
    return getattr(cfg, "text_config", None) or cfg


def spec_for(model_id: str) -> ModelSpec:
    if model_id not in REGISTRY:
        raise UnsupportedArchitectureError(
            f"{model_id!r} is not in the registry. Add an explicit ModelSpec and adapter; "
            "unregistered models are not instrumented heuristically."
        )
    return REGISTRY[model_id]


def resolve_sites(model: nn.Module, spec: ModelSpec | None = None) -> SiteMap:
    """Return the ordered site list and the backbone for a loaded wrapper."""
    model_type = getattr(model.config, "model_type", None)
    wrapper_class = type(model).__name__

    if model_type in _DENSE_FAMILIES:
        family, wrappers = _DENSE_FAMILIES[model_type]
        if wrapper_class not in wrappers:
            raise UnsupportedArchitectureError(
                f"model_type={model_type!r} but wrapper class {wrapper_class}; expected one of {sorted(wrappers)}."
            )
        if family == "gpt2":
            backbone, backbone_path = model.transformer, "transformer"
            layers, first, second, final = backbone.h, "ln_1", "ln_2", "ln_f"
            layers_path = "transformer.h"
        else:
            backbone, backbone_path = model.model, "model"
            layers, first, second, final = backbone.layers, "input_layernorm", "post_attention_layernorm", "norm"
            layers_path = "model.layers"
        first_type, hybrid, block_types = "pre_attn", False, None
    elif model_type in ("qwen3_5", "qwen3_5_text"):
        family = "qwen3_5"
        if wrapper_class not in _HYBRID_WRAPPERS:
            raise UnsupportedArchitectureError(f"Unexpected Qwen3.5 wrapper {wrapper_class}.")
        if wrapper_class == "Qwen3_5ForConditionalGeneration":
            backbone, backbone_path = model.model.language_model, "model.language_model"
        else:
            backbone, backbone_path = model.model, "model"
        layers, first, second, final = backbone.layers, "input_layernorm", "post_attention_layernorm", "norm"
        layers_path = f"{backbone_path}.layers"
        first_type, hybrid = "pre_mixer", True
        block_types = [str(layer.block_type) for layer in layers]
        if set(block_types) - {"linear_attention", "full_attention"}:
            raise UnsupportedArchitectureError(f"Unknown Qwen3.5 block types: {sorted(set(block_types))}")
    else:
        raise UnsupportedArchitectureError(
            f"model_type={model_type!r} ({wrapper_class}) has no explicit adapter."
        )

    tcfg = _text_config(model)
    num_layers = int(getattr(tcfg, "num_hidden_layers", getattr(tcfg, "n_layer", -1)))
    width = int(getattr(tcfg, "hidden_size", getattr(tcfg, "n_embd", -1)))
    if len(layers) != num_layers:
        raise UnsupportedArchitectureError(f"Config says {num_layers} layers but module has {len(layers)}.")

    if spec is not None:
        if spec.family != family:
            raise UnsupportedArchitectureError(f"Registry family {spec.family} != resolved family {family}.")
        if (spec.num_layers, spec.width) != (num_layers, width):
            raise UnsupportedArchitectureError(
                f"{spec.model_id}: registry expects L={spec.num_layers}, d={spec.width}; "
                f"loaded snapshot has L={num_layers}, d={width}."
            )
    norm_kind = spec.norm_kind if spec else ("LayerNorm" if family == "gpt2" else "RMSNorm")
    scale = _SCALE_PARAMETERIZATION[family]
    expected_norms = _NORM_CLASSES[family]

    sites: list[Site] = []

    def add(site_type: str, layer_idx: int, module: nn.Module, path: str, block_type: str | None):
        cls = type(module).__name__
        if cls not in expected_norms:
            raise UnsupportedArchitectureError(f"{path} is {cls}; expected {sorted(expected_norms)}.")
        site_id = "pre_final" if site_type == "pre_final" else f"{site_type}.{layer_idx:02d}"
        sites.append(Site(
            index=len(sites), site_id=site_id, site_type=site_type, layer=layer_idx, module_path=path,
            module_class=cls, norm_kind=norm_kind, eps=_eps(module), scale_parameterization=scale,
            block_type=block_type, effective_gain_mean=_effective_gain_mean(module, family), module=module,
        ))

    for ell, layer in enumerate(layers):
        bt = block_types[ell] if block_types else None
        add(first_type, ell, getattr(layer, first), f"{layers_path}.{ell}.{first}", bt)
        add("pre_mlp", ell, getattr(layer, second), f"{layers_path}.{ell}.{second}", bt)
    add("pre_final", num_layers, getattr(backbone, final), f"{backbone_path}.{final}", None)

    # Structural audits.
    if len(sites) != 2 * num_layers + 1:
        raise UnsupportedArchitectureError(f"Expected {2 * num_layers + 1} sites, found {len(sites)}.")
    if len({id(s.module) for s in sites}) != len(sites):
        raise UnsupportedArchitectureError("Site modules are not distinct objects.")
    for s in sites:
        if any(tok in s.module_path for tok in ("q_norm", "k_norm", "linear_attn.norm")):
            raise UnsupportedArchitectureError(f"Internal mixer norm selected as a residual site: {s.module_path}")

    return SiteMap(
        family=family, backbone=backbone, backbone_path=backbone_path, backbone_class=type(backbone).__name__,
        wrapper_class=wrapper_class, num_layers=num_layers, width=width, norm_kind=norm_kind, sites=sites,
        hybrid=hybrid, block_types=block_types, layers=layers,
    )


def excluded_internal_norms(model: nn.Module) -> list[str]:
    """Names of attention/mixer-internal norms that are deliberately *not* sites (for the record)."""
    names = []
    for name, _ in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("q_norm", "k_norm") or name.endswith("linear_attn.norm"):
            names.append(name)
    return names
