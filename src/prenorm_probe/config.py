"""Experiment configuration: YAML loading, defaults, validation.

Every run saves the *resolved* configuration (defaults plus overrides), so the
effective values are recorded rather than implied.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

SITE_TYPES = ("pre_attn", "pre_mlp", "pre_final")

DEFAULTS = {
    "name": None,
    "profile": None,
    "models": [],
    "revisions": {},  # model_id -> requested revision; default "main"
    "seed": 0,
    "init": "pretrained",  # "pretrained" (locked checkpoint) or "random" (same architecture, untrained, seeded)
    "device": "mps",
    "model_dtype": "float32",
    "measurement_dtype": "float32",
    "batch_size": 1,
    "max_length": 512,
    "num_samples": 64,
    "add_special_tokens": False,
    "use_cache": False,
    "attention": "eager",
    "sites": list(SITE_TYPES),
    "ratio_denominator_min": 1.0e-12,
    "warmup_tokens": 16,
    "require_compatibility_report": False,
    "corpus": {
        "path": None,
        "source": "local",  # "local" or "wikitext"
        "dataset": "Salesforce/wikitext",
        "dataset_config": "wikitext-2-raw-v1",
        "split": "test",
        "dataset_revision": "main",
        "min_chars": 256,
        "num_rows": 64,
        "selection_seed": 0,
    },
    "models_lock": "models.lock.json",
    "output_root": "runs",
    "compat_report_dir": "compat_reports",
    "smaller_fallback_config": None,
    "trajectory_tokens": 24,
    # Required when model_dtype is not float32: {"proxies": {target_model: float32_proxy_model},
    # "thresholds": {...optional overrides...}}. See prenorm_probe.dtype_validation.
    "dtype_validation": None,
    "dtype_report_dir": "dtype_reports",
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def resolve_path(path: str | Path | None) -> Path | None:
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown configuration keys in {path}: {sorted(unknown)}")
    cfg = _merge(DEFAULTS, raw)
    cfg["config_path"] = str(path.resolve())
    cfg["config_raw"] = raw
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    if not cfg["name"]:
        raise ValueError("Configuration needs a 'name'.")
    if not cfg["models"]:
        raise ValueError("Configuration lists no models.")
    if cfg.get("init", "pretrained") not in ("pretrained", "random"):
        raise ValueError(f"init={cfg['init']!r}: use 'pretrained' or 'random'.")
    if cfg["device"] not in ("mps", "cuda"):
        raise ValueError(f"device={cfg['device']!r}: supported devices are 'mps' (Mac) and 'cuda' (Colab profiles).")
    if cfg["model_dtype"] == "float64" or cfg["measurement_dtype"] != "float32":
        raise ValueError("measurement_dtype must be float32 and float64 is never used on MPS.")
    if cfg["model_dtype"] not in ("float32", "bfloat16", "float16"):
        raise ValueError(f"Unsupported model_dtype {cfg['model_dtype']!r}.")
    if cfg["model_dtype"] != "float32":
        # Lower precision is never switched to silently: the config must name, for every model, a
        # float32-runnable proxy on which `prenorm-validate-dtype` records the float32-vs-low-precision
        # comparison; the runner then refuses the model without a passing report.
        dv = cfg.get("dtype_validation") or {}
        proxies = dv.get("proxies") or {}
        missing = [m for m in cfg["models"] if m not in proxies]
        if missing:
            raise ValueError(
                f"model_dtype={cfg['model_dtype']!r} requires dtype_validation.proxies for every model; "
                f"missing: {missing}. See docs/measurement_protocol.md (dtype validation).")
        unknown = set(dv) - {"proxies", "thresholds"}
        if unknown:
            raise ValueError(f"Unknown dtype_validation keys: {sorted(unknown)}")
    if cfg["use_cache"]:
        raise ValueError("use_cache must be false for the measurement protocol.")
    if cfg["attention"] != "eager":
        raise ValueError("attention must be 'eager' for the supported families.")
    if cfg["add_special_tokens"]:
        raise ValueError("The baseline uses add_special_tokens=false.")
    if list(cfg["sites"]) != list(SITE_TYPES):
        raise ValueError(f"This version measures exactly the full site set {list(SITE_TYPES)}.")
    if cfg["batch_size"] < 1 or cfg["max_length"] < 2 or cfg["num_samples"] < 1:
        raise ValueError("batch_size, max_length and num_samples must be positive.")
    if not cfg["corpus"]["path"]:
        raise ValueError("corpus.path is required.")
    if cfg["corpus"]["source"] not in ("local", "wikitext"):
        raise ValueError("corpus.source must be 'local' or 'wikitext'.")
    if not (0.0 < float(cfg["ratio_denominator_min"]) < 1.0):
        raise ValueError("ratio_denominator_min must be a small positive number.")


def requested_revision(cfg: dict, model_id: str) -> str:
    return cfg["revisions"].get(model_id, "main")


def safe_model_dirname(model_id: str) -> str:
    return model_id.replace("/", "__")
