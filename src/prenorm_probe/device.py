"""Device checks, dtype policy, device assertions and environment reporting.

On the Mac the only supported device is ``torch.device("mps")``. A configuration
may instead name ``cuda`` explicitly (the Google Colab profiles for models too
large for the Mac). The device is never chosen automatically and there is no
fallback in either direction: an unavailable device is an error, never a CPU run.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

FALLBACK_VAR = "PYTORCH_ENABLE_MPS_FALLBACK"

SUPPORTED_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

TRACKED_PACKAGES = [
    "torch",
    "transformers",
    "huggingface_hub",
    "safetensors",
    "tokenizers",
    "datasets",
    "numpy",
    "matplotlib",
    "PyYAML",
    "pytest",
    "prenorm-probe",
]

# Optional accelerated-kernel packages. The hybrid profile requires that none of
# them is importable, so the native PyTorch reference path is what executes.
ACCELERATED_KERNEL_PACKAGES = ["kernels", "fla", "causal_conv1d", "flash_attn", "mamba_ssm"]


class MPSUnavailableError(RuntimeError):
    pass


def enforce_fallback_policy() -> str:
    """Reject an inherited CPU-fallback setting. Returns the effective value."""
    value = os.environ.get(FALLBACK_VAR)
    if value is not None and value.strip() != "0":
        raise RuntimeError(
            f"{FALLBACK_VAR}={value!r}: CPU fallback for unsupported MPS ops is forbidden. "
            "Use scripts/run_mps.sh or unset the variable."
        )
    return "0" if value is None else value


def require_mps() -> torch.device:
    """Return the MPS device or raise a descriptive error. Never falls back."""
    enforce_fallback_policy()
    if not torch.backends.mps.is_built():
        raise MPSUnavailableError(
            "This PyTorch build was compiled without MPS support. Install an arm64 macOS wheel "
            "of torch inside a native arm64 Python (not Rosetta)."
        )
    if not torch.backends.mps.is_available():
        raise MPSUnavailableError(
            "torch.backends.mps.is_available() is False. MPS needs Apple Silicon, macOS 12.3+, "
            "and a native arm64 interpreter. Model execution is aborted; no CPU substitute is run."
        )
    return torch.device("mps")


class CUDAUnavailableError(RuntimeError):
    pass


SUPPORTED_DEVICES = ("mps", "cuda")


def require_device(name: str) -> torch.device:
    """The configured device, or a descriptive error. No automatic selection, no fallback."""
    if name == "mps":
        return require_mps()
    if name == "cuda":
        if not torch.cuda.is_available():
            raise CUDAUnavailableError(
                "device=cuda but torch.cuda.is_available() is False. On Colab choose a GPU runtime "
                "(Runtime > Change runtime type). Nothing is run on the CPU instead.")
        # Exact float32: no TF32 shortcuts in matmuls or convolutions.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        return torch.device("cuda")
    raise ValueError(f"Unsupported device {name!r}; supported: {SUPPORTED_DEVICES}.")


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def empty_cache(device_type: str) -> None:
    if device_type == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    elif device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def device_memory(device_type: str) -> dict:
    if device_type == "cuda":
        if not torch.cuda.is_available():
            return {}
        free, total = torch.cuda.mem_get_info()
        return {"allocated": int(torch.cuda.memory_allocated()), "max_allocated": int(torch.cuda.max_memory_allocated()),
                "reserved": int(torch.cuda.memory_reserved()), "free": int(free), "total": int(total)}
    return mps_memory()


def cuda_info() -> dict | None:
    if not torch.cuda.is_available():
        return None
    p = torch.cuda.get_device_properties(0)
    return {"name": p.name, "total_memory_bytes": int(p.total_memory), "capability": f"{p.major}.{p.minor}",
            "cuda_version": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


def resolve_dtype(name: str) -> torch.dtype:
    if name == "float64":
        raise ValueError("float64 is not supported on MPS and is not used by this project.")
    if name not in SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported dtype {name!r}; choose from {sorted(SUPPORTED_DTYPES)}.")
    return SUPPORTED_DTYPES[name]


def assert_module_on_device(module: torch.nn.Module, device_type: str = "mps") -> dict:
    """Check every parameter and registered buffer. Returns an audit record."""
    bad = []
    n_params = n_buffers = 0
    dtypes: dict[str, int] = {}
    for name, p in module.named_parameters():
        n_params += 1
        dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + 1
        if p.device.type != device_type:
            bad.append(("parameter", name, str(p.device)))
    for name, b in module.named_buffers():
        n_buffers += 1
        if b.device.type != device_type:
            bad.append(("buffer", name, str(b.device)))
    if bad:
        preview = ", ".join(f"{kind} {name} on {dev}" for kind, name, dev in bad[:5])
        raise RuntimeError(f"{len(bad)} tensors are not on {device_type}: {preview}")
    return {
        "device": device_type,
        "parameters_checked": n_params,
        "buffers_checked": n_buffers,
        "parameter_dtypes": dtypes,
    }


def mps_memory() -> dict:
    """Memory observations from public torch.mps APIs (bytes)."""
    out = {}
    for name in ("current_allocated_memory", "driver_allocated_memory", "recommended_max_memory"):
        fn = getattr(torch.mps, name, None)
        if fn is not None:
            try:
                out[name] = int(fn())
            except Exception as exc:  # noqa: BLE001 - recorded, not hidden
                out[name] = f"unavailable: {exc}"
    return out


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def package_versions() -> dict:
    versions = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def accelerated_kernel_status() -> dict:
    """Which optional accelerated-kernel packages are importable (should be none)."""
    status = {}
    for pkg in ACCELERATED_KERNEL_PACKAGES:
        try:
            importlib.import_module(pkg)
            status[pkg] = "importable"
        except Exception:  # noqa: BLE001
            status[pkg] = "absent"
    return status


def hardware_info() -> dict:
    mem = _run(["sysctl", "-n", "hw.memsize"])
    return {
        "macos_version": platform.mac_ver()[0] or None,
        "macos_build": _run(["sw_vers", "-buildVersion"]),
        "chip": _run(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "machine": platform.machine(),
        "unified_memory_bytes": int(mem) if mem and mem.isdigit() else None,
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
    }


def environment_report() -> dict:
    report = {
        "hardware": hardware_info(),
        "packages": package_versions(),
        "platform": platform.platform(),
        "cuda": cuda_info(),
        "mps_built": bool(torch.backends.mps.is_built()),
        "mps_available": bool(torch.backends.mps.is_available()),
        FALLBACK_VAR: os.environ.get(FALLBACK_VAR),
        "accelerated_kernel_packages": accelerated_kernel_status(),
    }
    return report


def main_check_env(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the macOS/MPS environment for prenorm-probe.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON file for the report.")
    parser.add_argument("--device", default="mps", choices=list(SUPPORTED_DEVICES),
                        help="mps on the Mac (default); cuda only for the Colab profiles.")
    args = parser.parse_args(argv)

    report = environment_report()
    problems = []
    if args.device == "mps" and report["hardware"]["machine"] != "arm64":
        problems.append(
            f"Interpreter architecture is {report['hardware']['machine']!r}, not arm64 "
            "(Rosetta/x86 Python cannot use MPS)."
        )
    try:
        enforce_fallback_policy()
    except RuntimeError as exc:
        problems.append(str(exc))

    try:
        device = require_device(args.device)
        a = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
        norms = a.square().sum(dim=-1).sqrt()
        synchronize(device)
        report["device_smoke_op"] = {"input": a.tolist(), "row_l2": norms.tolist(), "device": str(norms.device)}
        report["device_memory"] = device_memory(device.type)
        report["cuda"] = cuda_info()
    except (MPSUnavailableError, CUDAUnavailableError) as exc:
        problems.append(str(exc))

    report["problems"] = problems
    report["status"] = "ok" if not problems else "failed"
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    if problems:
        print("\nEnvironment check FAILED:\n  - " + "\n  - ".join(problems), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main_check_env())
