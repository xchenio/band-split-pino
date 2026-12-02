"""Matched five-node regularizers in the exploratory coupling study."""
import torch
from scripts.allen_interval_pilot_core import interval_windows
from src.physics_equations_v1 import equation_residual
from src.time_fno import coefficient_energy, time_fields


def penalties(model, x, t, coords, scale, offset, c):
    kind = c["kind"]
    if kind == "none":
        return {}
    center, h, _ = interval_windows(t, c)
    q = center[:, None] + h[:, None] * torch.linspace(-1, 1, 5, device=t.device)
    inputs = x.repeat_interleave(5, dim=0)
    offsets = offset.repeat_interleave(5)
    if kind in ("coupled", "decoupled"):
        u, ut = time_fields(model, inputs, q.flatten(), coords, scale, offsets)
        factor = c["time_upper"] / scale
        if kind == "coupled":
            energy = coefficient_energy(equation_residual(u, ut, c) * factor)
        else:
            a = torch.fft.rfft(ut, norm="forward")[..., :c["resolved_max_mode"] + 1]
            minus_b = equation_residual(u, torch.zeros_like(ut), c)
            energy = coefficient_energy(a * factor) + coefficient_energy(minus_b * factor)
    elif kind in ("full", "low"):
        u = model(inputs, q.flatten(), coords) * scale + offsets[:, None]
        uf = torch.fft.rfft(u, norm="forward")
        k = torch.arange(uf.shape[-1], device=t.device, dtype=t.dtype) * (2 * torch.pi / c["length"])
        curvature = -uf * k.square() / scale
        if kind == "low":
            energy = coefficient_energy(curvature[..., :c["resolved_max_mode"] + 1])
        else:
            values = curvature.abs().square()
            energy = values[..., 0] + values[..., -1] + 2 * values[..., 1:-1].sum(-1)
    else:
        raise ValueError(kind)
    weights = t.new_tensor([1, 4, 2, 4, 1]) / 12
    return {kind: (energy.reshape(-1, 5) * weights).sum(1).mean()}
