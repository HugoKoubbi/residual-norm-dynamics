"""Residual-stream norms before normalization, measured on PyTorch MPS.

The MPS CPU-fallback policy is enforced here, before any submodule imports
torch: PyTorch reads PYTORCH_ENABLE_MPS_FALLBACK when it initialises the MPS
backend, so setting it later has no effect.
"""

import os
import sys

__version__ = "0.1.0"

_FALLBACK_VAR = "PYTORCH_ENABLE_MPS_FALLBACK"
_value = os.environ.get(_FALLBACK_VAR)
if _value is not None and _value.strip() != "0":
    raise RuntimeError(
        f"{_FALLBACK_VAR}={_value!r} is set. This project forbids silent CPU fallback for "
        f"unsupported MPS operations. Unset it or run through scripts/run_mps.sh (which sets it to 0)."
    )
if _value is None:
    if "torch" in sys.modules:
        # torch was imported before us with the variable unset; the PyTorch default is
        # fallback disabled, so the policy still holds. Record it explicitly anyway.
        pass
    os.environ[_FALLBACK_VAR] = "0"
