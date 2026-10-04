"""Hook lifecycle and per-token numerical measurements.

Independent of downloading, plotting and CLI parsing. A ``NormRecorder``
registers one forward *pre*-hook per site (so it sees the norm module's
incoming residual vector, not its output), reduces each ``[B, T, d]`` input to
``[B, T]`` scalars immediately on MPS, and removes every hook on exit, even
after an exception.

Inside hooks there is no ``.item()``, ``.cpu()`` or printing: those would
synchronise the GPU at every site.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .adapters import Site


class MeasurementError(RuntimeError):
    pass


@dataclass
class BatchMeasurement:
    """Compact per-batch arrays, all on the measurement device.

    l2:                    [S, B, T] float32, L2 norm over the last dim.
    activation_nonfinite:  [S, B, T] int32, number of nonfinite input components.
    attention_mask:        [B, T] bool, the original 2-D eligibility mask.
    dx2_step:              [S-1, B, T] float32, ||h_{s+1} - h_s||^2 between consecutive sites
                           (the mixer update, then the MLP update, of each block).
    dx2_block:             [L, B, T] float32, ||x_{l+1} - x_l||^2 between consecutive block
                           inputs (first-site inputs, with pre_final as x_L).
    du2_step / du2_block:  same shapes, for the unit directions x/||x||:
                           ||x_{k+1}/||x_{k+1}|| - x_k/||x_k|| ||^2 = 2 (1 - cos theta_k), in [0, 4].
                           NaN where a norm is <= direction_norm_min (direction undefined).
    """

    site_ids: list[str]
    l2: torch.Tensor
    activation_nonfinite: torch.Tensor
    attention_mask: torch.Tensor
    dx2_step: torch.Tensor | None = None
    dx2_block: torch.Tensor | None = None
    du2_step: torch.Tensor | None = None
    du2_block: torch.Tensor | None = None


def _extract_input(site_id: str, args: tuple, kwargs: dict) -> torch.Tensor:
    candidates = []
    if args:
        candidates.append(args[0])
    else:
        for key in ("hidden_states", "input", "x"):
            if key in kwargs:
                candidates.append(kwargs[key])
    if len(candidates) != 1 or not isinstance(candidates[0], torch.Tensor):
        raise MeasurementError(
            f"{site_id}: could not identify exactly one input tensor "
            f"(args={len(args)}, kwargs={sorted(kwargs)})."
        )
    return candidates[0]


def token_l2(x: torch.Tensor, measurement_dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token L2 norm over the last dim, and nonfinite-component counts.

    The cast to float32 happens on the tensor's own device before squaring. It creates
    a temporary; ``x`` itself is never modified.
    """
    xf = x.detach().to(dtype=measurement_dtype)
    l2 = xf.square().sum(dim=-1).sqrt()
    nonfinite = (~torch.isfinite(xf)).sum(dim=-1, dtype=torch.int32)
    return l2, nonfinite


class NormRecorder:
    """Context manager holding the pre-hooks for one measured model.

    Usage::

        with NormRecorder(sites, width) as rec:
            rec.begin_batch(attention_mask)
            backbone(...)
            batch = rec.end_batch()
    """

    def __init__(
        self,
        sites: list[Site],
        width: int,
        device_type: str = "mps",
        measurement_dtype: torch.dtype = torch.float32,
        direction_norm_min: float = 1e-12,
    ):
        if not sites:
            raise MeasurementError("No sites supplied.")
        if len({s.site_id for s in sites}) != len(sites):
            raise MeasurementError("Duplicate site ids.")
        if len({id(s.module) for s in sites}) != len(sites):
            raise MeasurementError("Site modules are not distinct objects.")
        self.sites = sites
        self.site_ids = [s.site_id for s in sites]
        self.width = width
        self.device_type = device_type
        self.measurement_dtype = measurement_dtype
        self.direction_norm_min = direction_norm_min
        self._handles: list = []
        self._active = False
        self._batch_shape: tuple[int, int] | None = None
        self._records: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._call_order: list[str] = []
        self.total_hook_calls = 0
        self.batches_completed = 0
        # Finite differences along depth. Only the previous site's vector and the previous
        # block input are held (bounded memory); each difference is reduced to [B, T] at once.
        first_type = sites[0].site_type
        self._block_sites = {s.site_id for s in sites if s.site_type in (first_type, "pre_final")}
        self._prev_x: torch.Tensor | None = None
        self._prev_block_x: torch.Tensor | None = None
        self._dx2_step: list[torch.Tensor] = []
        self._dx2_block: list[torch.Tensor] = []
        self._prev_u: torch.Tensor | None = None
        self._prev_block_u: torch.Tensor | None = None
        self._du2_step: list[torch.Tensor] = []
        self._du2_block: list[torch.Tensor] = []

    # ----- hook lifecycle -------------------------------------------------
    def _make_hook(self, site_id: str):
        # A factory binds site_id per hook, avoiding Python's late-binding loop bug.
        def observe(module: nn.Module, args: tuple, kwargs: dict):
            self.total_hook_calls += 1
            if self._batch_shape is None:
                raise MeasurementError(f"{site_id}: hook fired outside begin_batch()/end_batch().")
            x = _extract_input(site_id, args, kwargs)
            if x.ndim != 3:
                raise MeasurementError(f"{site_id}: expected [B,T,d], got shape {tuple(x.shape)}.")
            b, t, d = x.shape
            if (b, t) != self._batch_shape or d != self.width:
                raise MeasurementError(
                    f"{site_id}: shape {tuple(x.shape)} != expected "
                    f"[{self._batch_shape[0]},{self._batch_shape[1]},{self.width}]."
                )
            if x.device.type != self.device_type:
                raise MeasurementError(f"{site_id}: activation on {x.device}, expected {self.device_type}.")
            if site_id in self._records:
                raise MeasurementError(f"{site_id}: invoked more than once in one forward.")
            self._records[site_id] = token_l2(x, self.measurement_dtype)
            # clone(): .to(float32) is a no-op view of x for float32 models, and the model's
            # tensor must not be aliased across later computation.
            xf = x.detach().to(dtype=self.measurement_dtype).clone()
            # Unit direction x/||x||; undefined (NaN) where the norm is ~0, never regularised.
            n = self._records[site_id][0].unsqueeze(-1)
            uf = torch.where(n > self.direction_norm_min, xf / n, torch.full_like(xf, float("nan")))
            if self._prev_x is not None:
                self._dx2_step.append((xf - self._prev_x).square().sum(dim=-1))
                self._du2_step.append((uf - self._prev_u).square().sum(dim=-1))
            if site_id in self._block_sites:
                if self._prev_block_x is not None:
                    self._dx2_block.append((xf - self._prev_block_x).square().sum(dim=-1))
                    self._du2_block.append((uf - self._prev_block_u).square().sum(dim=-1))
                self._prev_block_x = xf
                self._prev_block_u = uf
            self._prev_x = xf
            self._prev_u = uf
            self._call_order.append(site_id)
            return None  # never modifies the forward

        return observe

    def __enter__(self) -> "NormRecorder":
        if self._active:
            raise MeasurementError("Recorder is already active.")
        try:
            for site in self.sites:
                handle = site.module.register_forward_pre_hook(self._make_hook(site.site_id), with_kwargs=True)
                self._handles.append((site.module, handle))
        except BaseException:
            self.remove_hooks()
            raise
        self._active = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.remove_hooks()
        self._batch_shape = None
        self._records = {}
        self._call_order = []
        self._reset_velocity()

    def remove_hooks(self) -> None:
        for _, handle in self._handles:
            handle.remove()
        self._handles = []
        self._active = False

    def hooks_attached(self) -> int:
        """Number of this recorder's hooks still attached to their modules (0 after exit)."""
        return sum(1 for module, handle in self._handles if handle.id in module._forward_pre_hooks)

    # ----- batch protocol -------------------------------------------------
    def begin_batch(self, attention_mask: torch.Tensor) -> None:
        if not self._active:
            raise MeasurementError("begin_batch() called outside the recorder context.")
        if attention_mask.ndim != 2:
            raise MeasurementError("The recorder needs the original 2-D [B,T] attention mask.")
        self._batch_shape = (int(attention_mask.shape[0]), int(attention_mask.shape[1]))
        self._mask = attention_mask.to(dtype=torch.bool)
        self._records = {}
        self._call_order = []
        self._reset_velocity()

    def _reset_velocity(self) -> None:
        self._prev_x = None
        self._prev_block_x = None
        self._dx2_step = []
        self._dx2_block = []
        self._prev_u = None
        self._prev_block_u = None
        self._du2_step = []
        self._du2_block = []

    def end_batch(self) -> BatchMeasurement:
        if self._batch_shape is None:
            raise MeasurementError("end_batch() without begin_batch().")
        missing = [s for s in self.site_ids if s not in self._records]
        if missing:
            raise MeasurementError(f"Sites not invoked in this forward: {missing[:5]} ({len(missing)} total).")
        if self._call_order != self.site_ids:
            raise MeasurementError(
                "Hook call order differs from the expected site order "
                f"(first mismatch near {next(i for i, (a, b) in enumerate(zip(self._call_order, self.site_ids)) if a != b)})."
            )
        l2 = torch.stack([self._records[s][0] for s in self.site_ids])
        nonfinite = torch.stack([self._records[s][1] for s in self.site_ids])
        empty = l2.new_zeros((0, *self._batch_shape))
        out = BatchMeasurement(
            list(self.site_ids), l2, nonfinite, self._mask,
            dx2_step=torch.stack(self._dx2_step) if self._dx2_step else empty,
            dx2_block=torch.stack(self._dx2_block) if self._dx2_block else empty,
            du2_step=torch.stack(self._du2_step) if self._du2_step else empty,
            du2_block=torch.stack(self._du2_block) if self._du2_block else empty,
        )
        self._batch_shape = None
        self._records = {}
        self._call_order = []
        self._reset_velocity()
        self.batches_completed += 1
        return out


def measure_batch(
    backbone: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    recorder: NormRecorder,
    position_ids: torch.Tensor | None = None,
    return_last_hidden_state: bool = False,
):
    """Run one causal backbone forward under the recorder.

    The backbone (not the LM wrapper) is called so the vocabulary-sized logits
    are never allocated; the full forward still runs, including the final norm,
    whose pre-hook captures the last unnormalised residual.
    """
    for name, t in (("input_ids", input_ids), ("attention_mask", attention_mask)):
        if t.device.type != recorder.device_type:
            raise MeasurementError(f"{name} is on {t.device}, expected {recorder.device_type}.")
    kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
    )
    if position_ids is not None:
        kwargs["position_ids"] = position_ids
    recorder.begin_batch(attention_mask)
    try:
        output = backbone(**kwargs)
    except BaseException:
        recorder._batch_shape = None
        recorder._records = {}
        recorder._call_order = []
        recorder._reset_velocity()
        raise
    result = recorder.end_batch()
    last = output.last_hidden_state if return_last_hidden_state else None
    del output
    return (result, last) if return_last_hidden_state else result


def select_eligible(batch: BatchMeasurement) -> dict[str, torch.Tensor]:
    """Keep non-padding tokens only (by attention mask), on one shared token axis.

    Returns ``l2 [S, N]``, ``activation_nonfinite [S, N]``, ``dx2_step [S-1, N]``,
    ``dx2_block [L, N]``, and ``batch_row``, ``position`` ``[N]`` (row-major over the
    batch, so order is stable).
    """
    mask = batch.attention_mask
    rows, positions = mask.nonzero(as_tuple=True)
    out = {
        "l2": batch.l2[:, rows, positions],
        "activation_nonfinite": batch.activation_nonfinite[:, rows, positions],
        "batch_row": rows,
        "position": positions,
    }
    if batch.dx2_step is not None:
        out["dx2_step"] = batch.dx2_step[:, rows, positions]
        out["dx2_block"] = batch.dx2_block[:, rows, positions]
        out["du2_step"] = batch.du2_step[:, rows, positions]
        out["du2_block"] = batch.du2_block[:, rows, positions]
    return out


def first_numerical_failure(l2: torch.Tensor, nonfinite: torch.Tensor) -> torch.Tensor | None:
    """Locate numerical problems on-device. Returns a small [K,2] index tensor or None.

    Two distinct failure types are tracked: nonfinite input components, and a
    nonfinite norm (which can also arise from overflow in the squared-norm
    reduction of finite activations).
    """
    bad = (nonfinite > 0) | ~torch.isfinite(l2)
    if not bool(bad.any()):
        return None
    return bad.nonzero()
