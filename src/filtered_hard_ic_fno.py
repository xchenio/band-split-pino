"""Conservation-preserving Hard-IC / Soft-IC operator family for advective shock PDEs.

Unifies Soft-IC, Naive Horizon-Scale Additive Hard-IC, Fast-Gate Additive Hard-IC,
and Conservation-Preserving Convex Relaxation Hard-IC under one exact JVP framework:

    u_hat(t, x) = u0_bar + alpha(t) * (u0(x) - u0_bar) + beta(t) * scale * N_theta(u0_norm, t, x)

where u0_bar = mean_x(u0) is the conserved spatial mean (k = 0 Fourier mode).
All historical sealed modules remain untouched.
"""
from __future__ import annotations

import torch
from src.band_split_fno import full_curvature_energy, make_backbone, tail_curvature_energy
from src.physics_equations_v1 import equation_residual
from src.time_fno import coefficient_energy

SUPPORTED_ANSATZ = (
    "soft",
    "naive_hard_tanh",
    "fast_gate_hard_exp",
    "convex_relax_hard",
)


def ansatz_weights(times: torch.Tensor, ansatz_kind: str, tau: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return scalar temporal weights (alpha(t), one_minus_alpha(t), beta(t)) of shape (batch,).

    Writing u_hat = u0 - (1 - alpha(t))*(u0 - u0_bar) + beta(t)*scale*N_theta guarantees
    bit-exact IEEE-754 identity u_hat(0, x) == u0(x) (0 ULPs) whenever 1 - alpha(0) == 0 and beta(0) == 0.
    """
    if ansatz_kind not in SUPPORTED_ANSATZ:
        raise ValueError(f"Unsupported ansatz_kind: {ansatz_kind}")
    zeros = torch.zeros_like(times)
    ones = torch.ones_like(times)
    if ansatz_kind == "soft":
        return zeros, ones, ones
    if tau <= 0.0:
        raise ValueError("tau must be strictly positive for Hard-IC ansatze")
    if ansatz_kind == "naive_hard_tanh":
        return ones, zeros, torch.tanh(times / tau)
    decay = torch.exp(-times / tau)
    gate = -torch.expm1(-times / tau)  # Exact 0.0 at t=0, high precision near t=0
    if ansatz_kind == "fast_gate_hard_exp":
        return ones, zeros, gate
    return decay, gate, gate


def generalized_ic_forward(
    model: torch.nn.Module,
    u0_norm: torch.Tensor,
    u0_phys: torch.Tensor,
    times: torch.Tensor,
    coordinates: torch.Tensor,
    scale: float,
    ansatz_kind: str,
    tau: float = 1.0,
) -> torch.Tensor:
    """Evaluate generalized IC ansatz -> physical field of shape (batch, grid)."""
    if u0_norm.shape != u0_phys.shape or u0_norm.ndim != 2:
        raise ValueError("u0_norm and u0_phys must have matching (batch, grid) shape")
    if times.shape != (u0_norm.shape[0],):
        raise ValueError("times must have shape (batch,)")
    u0_bar = u0_phys.mean(dim=-1, keepdim=True)
    u0_fluct = u0_phys - u0_bar
    _, one_minus_alpha, beta = ansatz_weights(times, ansatz_kind=ansatz_kind, tau=tau)
    raw = model(u0_norm, times, coordinates) * scale
    return u0_phys - one_minus_alpha[:, None] * u0_fluct + beta[:, None] * raw


def generalized_ic_predict_grid(
    model: torch.nn.Module,
    u0_norm: torch.Tensor,
    u0_phys: torch.Tensor,
    times: torch.Tensor,
    coordinates: torch.Tensor,
    scale: float,
    ansatz_kind: str,
    tau: float = 1.0,
) -> torch.Tensor:
    """Evaluate generalized IC operator across all query times -> shape (B, Nt, N)."""
    b, n = u0_norm.shape
    nt = times.numel()
    pred = generalized_ic_forward(
        model,
        u0_norm.repeat_interleave(nt, dim=0),
        u0_phys.repeat_interleave(nt, dim=0),
        times.repeat(b),
        coordinates,
        scale=scale,
        ansatz_kind=ansatz_kind,
        tau=tau,
    )
    return pred.reshape(b, nt, n)


def generalized_ic_time_fields(
    model: torch.nn.Module,
    u0_norm: torch.Tensor,
    u0_phys: torch.Tensor,
    times: torch.Tensor,
    coordinates: torch.Tensor,
    scale: float,
    ansatz_kind: str,
    tau: float = 1.0,
    create_graph: bool = True,
):
    """Exact forward-mode AD (JVP) for (u, u_t) under any generalized IC ansatz."""
    def call(t):
        return generalized_ic_forward(
            model, u0_norm, u0_phys, t, coordinates, scale=scale, ansatz_kind=ansatz_kind, tau=tau
        )

    return torch.autograd.functional.jvp(
        call, times, torch.ones_like(times), create_graph=create_graph, strict=False
    )


def generalized_band_split_terms(
    model: torch.nn.Module,
    u0_norm: torch.Tensor,
    u0_phys: torch.Tensor,
    times: torch.Tensor,
    coordinates: torch.Tensor,
    scale: float,
    c: dict,
    create_graph: bool = True,
) -> dict[str, torch.Tensor]:
    """Dimensionless low-band PDE residual and orthogonal low/tail/full curvature energies."""
    ansatz_kind = c["ansatz_kind"]
    tau = float(c.get("tau", 1.0))
    u, ut = generalized_ic_time_fields(
        model, u0_norm, u0_phys, times, coordinates,
        scale=scale, ansatz_kind=ansatz_kind, tau=tau, create_graph=create_graph,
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
