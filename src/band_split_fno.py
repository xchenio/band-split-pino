"""Stage C: Band-Split Dynamic PINO with Hard-IC evolution ansatz and orthogonal tail-curvature damping.

New versioned module; all sealed historical modules remain untouched.
"""
from __future__ import annotations

import torch
from src.periodic_position_fno import PositionTimeFNO1d
from src.physics_equations_v1 import equation_residual
from src.time_fno import TimeFNO1d, coefficient_energy


def make_backbone(c):
    position = c.get("position", "linear")
    if position == "linear":
        return TimeFNO1d(c["width"], c["modes"], c["layers"])
    return PositionTimeFNO1d(
        c["width"],
        c["modes"],
        c["layers"],
        position=position,
        length=c["length"],
        position_center=c["position_center"],
        position_scale=c["position_scale"],
    )


def time_gate(times: torch.Tensor, tau: float, gate_kind: str = "tanh") -> torch.Tensor:
    if tau <= 0:
        raise ValueError("time gate scale tau must be positive")
    if gate_kind == "tanh":
        return torch.tanh(times / tau)
    if gate_kind == "linear":
        return times / tau
    raise ValueError(f"unknown gate_kind: {gate_kind}")


def hard_ic_forward(
    model: torch.nn.Module,
    u0_norm: torch.Tensor,
    u0_phys: torch.Tensor,
    times: torch.Tensor,
    coordinates: torch.Tensor,
    scale: float,
    tau: float,
    gate_kind: str = "tanh",
) -> torch.Tensor:
    """Predict physical field u(t, x) = u0_phys(x) + gate(t/tau) * scale * model(u0_norm, t, x)."""
    if u0_norm.shape != u0_phys.shape or u0_norm.ndim != 2:
        raise ValueError("u0_norm and u0_phys must have matching (batch, grid) shape")
    gate = time_gate(times, tau=tau, gate_kind=gate_kind)[:, None]
    delta = model(u0_norm, times, coordinates)
    return u0_phys + gate * (scale * delta)


def hard_ic_predict_grid(
    model: torch.nn.Module,
    u0_norm: torch.Tensor,
    u0_phys: torch.Tensor,
    times: torch.Tensor,
    coordinates: torch.Tensor,
    scale: float,
    tau: float,
    gate_kind: str = "tanh",
) -> torch.Tensor:
    """Evaluate Hard-IC operator on a batch of trajectories across all times -> (B, Nt, N)."""
    b, n = u0_norm.shape
    nt = times.numel()
    pred = hard_ic_forward(
        model,
        u0_norm.repeat_interleave(nt, dim=0),
        u0_phys.repeat_interleave(nt, dim=0),
        times.repeat(b),
        coordinates,
        scale=scale,
        tau=tau,
        gate_kind=gate_kind,
    )
    return pred.reshape(b, nt, n)


def hard_ic_time_fields(
    model: torch.nn.Module,
    u0_norm: torch.Tensor,
    u0_phys: torch.Tensor,
    times: torch.Tensor,
    coordinates: torch.Tensor,
    scale: float,
    tau: float,
    gate_kind: str = "tanh",
    create_graph: bool = True,
):
    """Exact forward-mode AD (JVP) for u and u_t under the Hard-IC evolution ansatz."""
    def call(t):
        return hard_ic_forward(model, u0_norm, u0_phys, t, coordinates, scale, tau, gate_kind)

    return torch.autograd.functional.jvp(
        call, times, torch.ones_like(times), create_graph=create_graph, strict=False
    )


def tail_curvature_energy(u: torch.Tensor, max_low_mode: int, length: float = 1.0) -> torch.Tensor:
    """Parseval mean-square of spatial curvature restricted to high modes (max_low_mode + 1 .. N//2).

    Together with low-band curvature (0 .. max_low_mode), this equals full-spectrum curvature exactly.
    """
    n = u.shape[-1]
    if n % 2 != 0 or not (0 <= max_low_mode < n // 2):
        raise ValueError("even grid and 0 <= max_low_mode < n//2 required")
    uf = torch.fft.rfft(u, norm="forward")
    k = torch.arange(uf.shape[-1], device=u.device, dtype=u.dtype) * (2.0 * torch.pi / length)
    curv_sq = (-k.square() * uf).abs().square()
    tail = curv_sq[..., max_low_mode + 1 :]
    if tail.shape[-1] == 1:
        return tail[..., 0]
    return 2.0 * tail[..., :-1].sum(dim=-1) + tail[..., -1]


def full_curvature_energy(u: torch.Tensor, length: float = 1.0) -> torch.Tensor:
    """Full-spectrum Parseval mean-square of spatial curvature (0 .. N//2, Nyquist counted once)."""
    n = u.shape[-1]
    if n % 2 != 0:
        raise ValueError("even grid required")
    uf = torch.fft.rfft(u, norm="forward")
    k = torch.arange(uf.shape[-1], device=u.device, dtype=u.dtype) * (2.0 * torch.pi / length)
    curv_sq = (-k.square() * uf).abs().square()
    return curv_sq[..., 0] + 2.0 * curv_sq[..., 1:-1].sum(dim=-1) + curv_sq[..., -1]


def band_split_terms(
    model: torch.nn.Module,
    u0_norm: torch.Tensor,
    u0_phys: torch.Tensor,
    times: torch.Tensor,
    coordinates: torch.Tensor,
    scale: float,
    c: dict,
    create_graph: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute dimensionless low-band PDE residual, low-band curvature, tail curvature, and full curvature."""
    tau = float(c.get("tau", c.get("time_upper", 1.0)))
    gate_kind = c.get("gate_kind", "tanh")
    u, ut = hard_ic_time_fields(
        model, u0_norm, u0_phys, times, coordinates, scale, tau, gate_kind, create_graph=create_graph
    )
    band = int(c["resolved_max_mode"])
    length = float(c.get("length", 1.0))
    time_scale = float(c.get("time_upper", 1.0)) / scale

    res_low = equation_residual(u, ut, c) * time_scale
    pde_low = coefficient_energy(res_low).mean()

    uf_low = torch.fft.rfft(u, norm="forward")[..., : band + 1]
    k_low = torch.arange(band + 1, device=u.device, dtype=u.dtype) * (2.0 * torch.pi / length)
    curv_low = coefficient_energy(-k_low.square() * uf_low).mean() / (scale ** 2)
    curv_tail = tail_curvature_energy(u, band, length=length).mean() / (scale ** 2)
    curv_full = full_curvature_energy(u, length=length).mean() / (scale ** 2)
    return dict(
        pde_low=pde_low,
        curv_low=curv_low,
        curv_tail=curv_tail,
        curv_full=curv_full,
    )


def ema_multiplier_update(
    current_mult: float,
    data_grad_norm: float,
    pen_grad_norm: float,
    target_rho: float,
    initial_unit_weight: float,
    ema_decay: float = 0.8,
    min_factor: float = 0.25,
    max_factor: float = 4.0,
) -> float:
    """Smoothly track target gradient-norm ratio while clamping extreme batch fluctuations."""
    if target_rho <= 0.0 or pen_grad_norm <= 1e-12 or data_grad_norm <= 1e-12:
        return current_mult
    instant_unit = data_grad_norm / pen_grad_norm
    lo = min_factor * initial_unit_weight
    hi = max_factor * initial_unit_weight
    clamped_unit = max(lo, min(hi, instant_unit))
    target_mult = target_rho * clamped_unit
    return float(ema_decay * current_mult + (1.0 - ema_decay) * target_mult)
