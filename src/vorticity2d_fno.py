"""Stage B: 2D periodic incompressible vorticity Navier-Stokes (Kolmogorov-forced) spectral solver,
continuous-time 2D FNO, radial energy spectrum diagnostics, and 2D Band-Split Dynamic PINO losses.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn


# ---------------- 2D Pseudospectral Reference Solver (NumPy float64) ----------------

def kolmogorov_forcing(nx: int, length: float = 1.0, amplitude: float = 0.1) -> np.ndarray:
    """Li et al. (ICLR 2021) periodic vorticity forcing f(x, y) = A * (sin(2*pi*(x+y)) + cos(2*pi*(x+y)))."""
    coords = np.arange(nx, dtype=np.float64) * (length / nx)
    x, y = np.meshgrid(coords, coords, indexing="ij")
    arg = 2.0 * np.pi * (x + y) / length
    return amplitude * (np.sin(arg) + np.cos(arg))


def sample_initial_vorticity(ids, nx: int = 64, length: float = 1.0, max_mode: int = 8) -> np.ndarray:
    """Deterministic Gaussian-random-field initial vorticity with spectral decay (k^2 + tau^2)^(-alpha/2)."""
    coords = np.arange(nx, dtype=np.float64) * (length / nx)
    x, y = np.meshgrid(coords, coords, indexing="ij")
    fields = np.zeros((len(ids), nx, nx), dtype=np.float64)
    tau = 3.0
    for idx, case_id in enumerate(ids):
        rng = np.random.default_rng(int(case_id))
        w = np.zeros((nx, nx), dtype=np.float64)
        for mx in range(-max_mode, max_mode + 1):
            for my in range(0, max_mode + 1):
                if mx == 0 and my == 0:
                    continue
                if my == 0 and mx < 0:
                    continue
                amp = (mx * mx + my * my + tau * tau) ** (-1.25)
                c_cos = rng.standard_normal() * amp
                c_sin = rng.standard_normal() * amp
                phase = 2.0 * np.pi * (mx * x + my * y) / length
                w += c_cos * np.cos(phase) + c_sin * np.sin(phase)
        w = w - w.mean()
        rms = math.sqrt(float(np.mean(w * w)))
        fields[idx] = w / max(rms, 1e-12)
    return fields


def _wavenumbers_2d_np(nx: int, length: float = 1.0):
    kx_1d = 2.0 * np.pi * np.fft.fftfreq(nx, d=length / nx)
    ky_1d = 2.0 * np.pi * np.fft.rfftfreq(nx, d=length / nx)
    kx, ky = np.meshgrid(kx_1d, ky_1d, indexing="ij")
    k2 = kx * kx + ky * ky
    return kx, ky, k2


def _dealiased_advection_np(wh: np.ndarray, kx: np.ndarray, ky: np.ndarray, k2: np.ndarray, nx: int) -> np.ndarray:
    """3/2-rule (or 2x zero-padded) dealiased Fourier transform of div(u * w) = d_x(u w) + d_y(v w)."""
    inv_k2 = np.zeros_like(k2)
    mask_nz = k2 > 0
    inv_k2[..., mask_nz] = 1.0 / k2[..., mask_nz]
    psih = wh * inv_k2
    uh = 1j * ky * psih
    vh = -1j * kx * psih

    # Zero-out top 1/3 modes before physical product (exact Orszag 2/3 dealiasing on fine solver grid)
    cutoff = nx // 3
    mx = np.abs(np.fft.fftfreq(nx) * nx)[:, None]
    my = (np.fft.rfftfreq(nx) * nx)[None, :]
    keep = (mx <= cutoff) & (my <= cutoff)

    w_phys = np.fft.irfft2(wh * keep, s=(nx, nx), axes=(-2, -1))
    u_phys = np.fft.irfft2(uh * keep, s=(nx, nx), axes=(-2, -1))
    v_phys = np.fft.irfft2(vh * keep, s=(nx, nx), axes=(-2, -1))

    uw_h = np.fft.rfft2(u_phys * w_phys, axes=(-2, -1)) * keep
    vw_h = np.fft.rfft2(v_phys * w_phys, axes=(-2, -1)) * keep
    return 1j * kx * uw_h + 1j * ky * vw_h


def solve_vorticity_trajectories(
    w0: np.ndarray,
    times,
    nu: float = 1e-3,
    dt: float = 2e-3,
    length: float = 1.0,
    forcing_amp: float = 0.1,
) -> np.ndarray:
    """Exact integrating-factor RK4 pseudospectral solver for 2D periodic vorticity Navier-Stokes."""
    w0 = np.asarray(w0, dtype=np.float64)
    b, nx, ny = w0.shape
    if nx != ny or nx % 2 != 0:
        raise ValueError("square even spatial grid required")
    times = [float(t) for t in times]
    if times[0] != 0.0 or any(t2 <= t1 for t1, t2 in zip(times, times[1:])):
        raise ValueError("strictly increasing times starting at 0.0 required")

    kx, ky, k2 = _wavenumbers_2d_np(nx, length)
    fh = np.fft.rfft2(kolmogorov_forcing(nx, length, forcing_amp))[None, :, :]
    wh = np.fft.rfft2(w0, axes=(-2, -1))
    wh[:, 0, 0] = 0.0

    out = np.empty((b, len(times), nx, nx), dtype=np.float64)
    out[:, 0] = w0
    t_curr = 0.0

    for ti in range(1, len(times)):
        t_target = times[ti]
        n_steps = max(1, int(round((t_target - t_curr) / dt)))
        h = (t_target - t_curr) / n_steps
        decay_half = np.exp(-0.5 * nu * k2 * h)[None, :, :]
        decay_full = decay_half * decay_half

        for _ in range(n_steps):
            k1 = fh - _dealiased_advection_np(wh, kx, ky, k2, nx)
            w2 = decay_half * (wh + 0.5 * h * k1)
            k2_rhs = fh - _dealiased_advection_np(w2, kx, ky, k2, nx)
            w3 = decay_half * wh + 0.5 * h * k2_rhs
            k3_rhs = fh - _dealiased_advection_np(w3, kx, ky, k2, nx)
            w4 = decay_full * wh + h * decay_half * k3_rhs
            k4_rhs = fh - _dealiased_advection_np(w4, kx, ky, k2, nx)
            wh = (
                decay_full * wh
                + (h / 6.0)
                * (decay_full * k1 + 2.0 * decay_half * (k2_rhs + k3_rhs) + k4_rhs)
            )
            wh[:, 0, 0] = 0.0
        out[:, ti] = np.fft.irfft2(wh, s=(nx, nx), axes=(-2, -1))
        t_curr = t_target
    return out


def downsample_spectral_2d(fields: np.ndarray, target_nx: int) -> np.ndarray:
    """Downsample periodic fields by direct physical subsampling on collocation nodes."""
    nx = fields.shape[-1]
    if nx % target_nx != 0:
        raise ValueError("target_nx must divide source nx")
    stride = nx // target_nx
    return fields[..., ::stride, ::stride].copy()


# ---------------- 2D Physical Diagnostics (Velocity, Energy Spectrum, Enstrophy) ----------------

def vorticity_to_velocity_np(w: np.ndarray, length: float = 1.0):
    nx = w.shape[-1]
    kx, ky, k2 = _wavenumbers_2d_np(nx, length)
    inv_k2 = np.zeros_like(k2)
    nz = k2 > 0
    inv_k2[nz] = 1.0 / k2[nz]
    wh = np.fft.rfft2(w, axes=(-2, -1))
    psih = wh * inv_k2
    u = np.fft.irfft2(1j * ky * psih, s=(nx, nx), axes=(-2, -1))
    v = np.fft.irfft2(-1j * kx * psih, s=(nx, nx), axes=(-2, -1))
    return u, v


def radial_kinetic_energy_spectrum_np(w: np.ndarray, length: float = 1.0, k_max: int | None = None) -> np.ndarray:
    """Isotropically shell-averaged kinetic energy spectrum E(k) for integer shells k = 1 .. k_max."""
    w = np.asarray(w, dtype=np.float64)
    nx = w.shape[-1]
    if k_max is None:
        k_max = nx // 2 - 1
    kx_int = np.fft.fftfreq(nx) * nx
    ky_int = np.fft.fftfreq(nx) * nx
    mx, my = np.meshgrid(kx_int, ky_int, indexing="ij")
    shell = np.rint(np.sqrt(mx * mx + my * my)).astype(int)
    k2_phys = ((2.0 * np.pi / length) ** 2) * (mx * mx + my * my)

    wf = np.fft.fft2(w, axes=(-2, -1), norm="forward")
    ke_modes = np.zeros_like(wf.real)
    nz = k2_phys > 0
    ke_modes[..., nz] = 0.5 * (np.abs(wf[..., nz]) ** 2) / k2_phys[nz]

    spec = np.zeros(w.shape[:-2] + (k_max,), dtype=np.float64)
    for k in range(1, k_max + 1):
        mask = shell == k
        spec[..., k - 1] = ke_modes[..., mask].sum(axis=-1)
    return spec


def enstrophy_np(w: np.ndarray, length: float = 1.0) -> np.ndarray:
    """Physical enstrophy 0.5 * integral(w^2 dx dy)."""
    return 0.5 * (length ** 2) * np.mean(np.asarray(w, dtype=np.float64) ** 2, axis=(-2, -1))


# ---------------- PyTorch 2D Continuous-Time FNO & Dealiased 2D PDE Losses ----------------

class SpectralConv2d(nn.Module):
    def __init__(self, channels: int, modes_x: int, modes_y: int):
        super().__init__()
        self.modes_x = modes_x
        self.modes_y = modes_y
        scale = 1.0 / (channels * channels)
        self.weights_pos = nn.Parameter(
            scale * torch.randn(channels, channels, modes_x, modes_y, dtype=torch.cfloat)
        )
        self.weights_neg = nn.Parameter(
            scale * torch.randn(channels, channels, modes_x, modes_y, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, Nx, Ny)
        nx, ny = x.shape[-2], x.shape[-1]
        x_ft = torch.fft.rfft2(x, dim=(-2, -1))
        mx = min(self.modes_x, nx // 2)
        my = min(self.modes_y, x_ft.shape[-1])
        out_ft = torch.zeros_like(x_ft)
        out_ft[:, :, :mx, :my] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, :mx, :my], self.weights_pos[:, :, :mx, :my]
        )
        out_ft[:, :, -mx:, :my] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, -mx:, :my], self.weights_neg[:, :, :mx, :my]
        )
        return torch.fft.irfft2(out_ft, s=(nx, ny), dim=(-2, -1))


class TimeFNO2d(nn.Module):
    """Continuous-time periodic 2D FNO with smooth trigonometric spatial features and zero-initialized head."""
    def __init__(self, width: int = 20, modes: int = 8, layers: int = 4, length: float = 1.0):
        super().__init__()
        self.width = width
        self.modes = modes
        self.layers = layers
        self.length = length
        # Channels: [w0, sin(2pi x/L), cos(2pi x/L), sin(2pi y/L), cos(2pi y/L), t]
        self.lift = nn.Conv2d(6, width, 1)
        self.spectral = nn.ModuleList([SpectralConv2d(width, modes, modes) for _ in range(layers)])
        self.local = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.project = nn.Sequential(
            nn.Conv2d(width, width, 1), nn.GELU(), nn.Conv2d(width, 1, 1)
        )
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, w0: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        if w0.ndim != 3 or times.shape != (w0.shape[0],):
            raise ValueError("expected w0=(B, Nx, Ny) and times=(B,)")
        b, nx, ny = w0.shape
        cx = torch.arange(nx, device=w0.device, dtype=w0.dtype) * (2.0 * torch.pi / nx)
        cy = torch.arange(ny, device=w0.device, dtype=w0.dtype) * (2.0 * torch.pi / ny)
        gx, gy = torch.meshgrid(cx, cy, indexing="ij")
        feats = torch.stack(
            [
                w0,
                torch.sin(gx).expand(b, -1, -1),
                torch.cos(gx).expand(b, -1, -1),
                torch.sin(gy).expand(b, -1, -1),
                torch.cos(gy).expand(b, -1, -1),
                times[:, None, None].expand(b, nx, ny),
            ],
            dim=1,
        )
        h = self.lift(feats)
        for spec, loc in zip(self.spectral, self.local):
            h = torch.nn.functional.gelu(spec(h) + loc(h))
        return self.project(h).squeeze(1)


def predict_field_2d(
    model: TimeFNO2d,
    w0_norm: torch.Tensor,
    w0_phys: torch.Tensor,
    times: torch.Tensor,
    scale: float,
    hard_ic: bool = False,
    tau: float = 1.0,
) -> torch.Tensor:
    raw = model(w0_norm, times) * scale
    if hard_ic:
        gate = torch.tanh(times / tau)[:, None, None]
        return w0_phys + gate * raw
    offset = w0_phys.mean(dim=(-2, -1), keepdim=True)
    return offset + raw


def time_fields_2d(
    model: TimeFNO2d,
    w0_norm: torch.Tensor,
    w0_phys: torch.Tensor,
    times: torch.Tensor,
    scale: float,
    hard_ic: bool = False,
    tau: float = 1.0,
    create_graph: bool = True,
):
    def call(t):
        return predict_field_2d(model, w0_norm, w0_phys, t, scale, hard_ic=hard_ic, tau=tau)

    return torch.autograd.functional.jvp(
        call, times, torch.ones_like(times), create_graph=create_graph, strict=False
    )


def _low_band_mask_2d(nx: int, ny: int, max_mode: int, device, dtype=torch.bool) -> torch.Tensor:
    mx = (torch.fft.fftfreq(nx, device=device) * nx).abs()
    my = (torch.fft.fftfreq(ny, device=device) * ny).abs()
    gx, gy = torch.meshgrid(mx, my, indexing="ij")
    return ((gx <= max_mode) & (gy <= max_mode)).to(dtype)


def dealiased_advection_2d_torch(w: torch.Tensor, length: float = 1.0) -> torch.Tensor:
    """2x oversampled (exact quadratic dealiasing) conservative advection div(u * w) in Fourier space."""
    b, nx, ny = w.shape
    if nx != ny or nx % 2 != 0:
        raise ValueError("square even grid required")
    wf = torch.fft.fft2(w, dim=(-2, -1), norm="forward")
    kx_1d = 2.0 * torch.pi * torch.fft.fftfreq(nx, d=length / nx, device=w.device, dtype=w.dtype)
    kx, ky = torch.meshgrid(kx_1d, kx_1d, indexing="ij")
    k2 = kx.square() + ky.square()
    inv_k2 = torch.where(k2 > 0, 1.0 / torch.where(k2 > 0, k2, torch.ones_like(k2)), torch.zeros_like(k2))
    psif = wf * inv_k2
    uf = 1j * ky * psif
    vf = -1j * kx * psif

    def embed_2x(spec):
        fine = torch.zeros((b, 2 * nx, 2 * ny), dtype=spec.dtype, device=spec.device)
        h = nx // 2
        # Place quadrants [0..h-1] and [-h..-1], halving Nyquist lines
        s = spec.clone()
        s[:, h, :] *= 0.5
        s[:, :, h] *= 0.5
        fine[:, : h + 1, : h + 1] = s[:, : h + 1, : h + 1]
        fine[:, -h:, : h + 1] = s[:, -h:, : h + 1]
        fine[:, : h + 1, -h:] = s[:, : h + 1, -h:]
        fine[:, -h:, -h:] = s[:, -h:, -h:]
        # Symmetrize split Nyquist (+/- h)
        fine[:, -h, :] = fine[:, h, :]
        fine[:, :, -h] = fine[:, :, h]
        return torch.fft.ifft2(fine, dim=(-2, -1), norm="forward").real

    w_fine = embed_2x(wf)
    u_fine = embed_2x(uf)
    v_fine = embed_2x(vf)

    uw_fine_f = torch.fft.fft2(u_fine * w_fine, dim=(-2, -1), norm="forward")
    vw_fine_f = torch.fft.fft2(v_fine * w_fine, dim=(-2, -1), norm="forward")

    def restrict_1x(fine_spec):
        out = torch.zeros((b, nx, ny), dtype=fine_spec.dtype, device=fine_spec.device)
        h = nx // 2
        out[:, :h, :h] = fine_spec[:, :h, :h]
        out[:, -h:, :h] = fine_spec[:, -h:, :h]
        out[:, :h, -h:] = fine_spec[:, :h, -h:]
        out[:, -h:, -h:] = fine_spec[:, -h:, -h:]
        return out

    uw_f = restrict_1x(uw_fine_f)
    vw_f = restrict_1x(vw_fine_f)
    return 1j * kx * uw_f + 1j * ky * vw_f


def vorticity_penalties_2d(
    model: TimeFNO2d,
    w0_norm: torch.Tensor,
    w0_phys: torch.Tensor,
    times: torch.Tensor,
    forcing_f: torch.Tensor,
    scale: float,
    c: dict,
    create_graph: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute dimensionless 2D low-band PDE residual, low-band curvature, tail curvature, and full curvature."""
    hard_ic = bool(c.get("hard_ic", False))
    tau = float(c.get("tau", c.get("time_upper", 1.0)))
    w, wt = time_fields_2d(model, w0_norm, w0_phys, times, scale, hard_ic=hard_ic, tau=tau, create_graph=create_graph)
    _, nx, ny = w.shape
    length = float(c.get("length", 1.0))
    nu = float(c["diffusion"])
    band = int(c["resolved_max_mode"])
    t_scale = float(c.get("time_upper", 1.0)) / scale

    wf = torch.fft.fft2(w, dim=(-2, -1), norm="forward")
    wtf = torch.fft.fft2(wt, dim=(-2, -1), norm="forward")
    adv_f = dealiased_advection_2d_torch(w, length=length)

    kx_1d = 2.0 * torch.pi * torch.fft.fftfreq(nx, d=length / nx, device=w.device, dtype=w.dtype)
    kx, ky = torch.meshgrid(kx_1d, kx_1d, indexing="ij")
    k2 = kx.square() + ky.square()

    res_f = (wtf + adv_f + nu * k2 * wf - forcing_f[None, :, :]) * t_scale
    low_mask = _low_band_mask_2d(nx, ny, band, w.device)
    tail_mask = ~low_mask

    pde_low = (res_f.abs().square() * low_mask).sum(dim=(-2, -1)).mean()
    lap_sq = ((-k2 * wf) / scale).abs().square()
    curv_low = (lap_sq * low_mask).sum(dim=(-2, -1)).mean()
    curv_tail = (lap_sq * tail_mask).sum(dim=(-2, -1)).mean()
    curv_full = lap_sq.sum(dim=(-2, -1)).mean()
    return dict(
        pde_low=pde_low,
        curv_low=curv_low,
        curv_tail=curv_tail,
        curv_full=curv_full,
    )
