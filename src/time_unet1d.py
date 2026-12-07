"""Continuous-time periodic 1D U-Net backbone for cross-architecture universality verification.

Purely spatial-domain multi-scale convolutional encoder-decoder (zero Fourier/FFT layers)
with explicit circular boundary wrapping, deterministic dyadic restriction/prolongation,
smooth GELU activations (exact forward-mode JVP + reverse-mode double-AD compatible),
and zero-initialized output head (~35k real parameters, matching TimeFNO1d's 34.2k).
"""
from __future__ import annotations

import torch
from torch import nn


class CircularConv1dBlock(nn.Module):
    """3-tap periodic 1D convolution using explicit circular tensor concatenation."""
    def __init__(self, in_channels: int, out_channels: int, residual: bool = False):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=0)
        self.act = nn.GELU()
        self.residual = residual and (in_channels == out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded = torch.cat([x[..., -1:], x, x[..., :1]], dim=-1)
        y = self.act(self.conv(padded))
        return x + y if self.residual else y


def periodic_downsample_2x(x: torch.Tensor) -> torch.Tensor:
    """Deterministic periodic 2x dyadic average restriction: (B, C, 2N) -> (B, C, N)."""
    if x.shape[-1] % 2 != 0:
        raise ValueError("even spatial grid required for dyadic downsampling")
    return 0.5 * (x[..., 0::2] + x[..., 1::2])


def periodic_upsample_2x(x: torch.Tensor) -> torch.Tensor:
    """Deterministic periodic 2x linear prolongation: (B, C, N) -> (B, C, 2N)."""
    mid = 0.5 * (x + torch.roll(x, shifts=-1, dims=-1))
    b, c, n = x.shape
    return torch.stack([x, mid], dim=-1).reshape(b, c, 2 * n)


class PeriodicTimeUNet1d(nn.Module):
    """Parameter-matched (~35k) continuous-time periodic 1D U-Net with (u0, times, coordinates) interface."""
    def __init__(self, base_channels: int = 16, length: float = 2.0):
        super().__init__()
        c = base_channels
        self.base_channels = c
        self.length = float(length)

        # Lift [u0, sin(2*pi*x/L), cos(2*pi*x/L), t] -> C
        self.lift = nn.Conv1d(4, c, kernel_size=1)

        # Encoder level 0 (N)
        self.enc0_a = CircularConv1dBlock(c, c, residual=True)
        self.enc0_b = CircularConv1dBlock(c, c, residual=True)
        self.down1_proj = nn.Conv1d(c, 2 * c, kernel_size=1)

        # Encoder level 1 (N / 2)
        self.enc1_a = CircularConv1dBlock(2 * c, 2 * c, residual=True)
        self.enc1_b = CircularConv1dBlock(2 * c, 2 * c, residual=True)
        self.down2_proj = nn.Conv1d(2 * c, 3 * c, kernel_size=1)

        # Bottleneck level 2 (N / 4)
        self.mid_a = CircularConv1dBlock(3 * c, 3 * c, residual=True)
        self.mid_b = CircularConv1dBlock(3 * c, 3 * c, residual=True)

        # Decoder level 1 (N / 2): concat [up(3C), skip1(2C)] = 5C -> 2C
        self.dec1 = CircularConv1dBlock(5 * c, 2 * c, residual=False)

        # Decoder level 0 (N): concat [up(2C), skip0(C)] = 3C -> C
        self.dec0 = CircularConv1dBlock(3 * c, c, residual=False)

        # Output projection with zero-initialized final head
        self.project = nn.Sequential(
            nn.Conv1d(c, c, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(c, 1, kernel_size=1),
        )
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, u0: torch.Tensor, times: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        if u0.ndim != 2 or times.shape != (u0.shape[0],):
            raise ValueError("expected u0=(batch, grid) and times=(batch,)")
        x = torch.as_tensor(coordinates, device=u0.device, dtype=u0.dtype).flatten()
        if x.numel() != u0.shape[-1] or x.numel() % 4 != 0:
            raise ValueError("coordinate length mismatch or grid not divisible by 4")

        phase = (2.0 * torch.pi / self.length) * x
        feats = torch.stack(
            [
                u0,
                torch.sin(phase).expand_as(u0),
                torch.cos(phase).expand_as(u0),
                times[:, None].expand_as(u0),
            ],
            dim=1,
        )
        h0 = self.lift(feats)
        h0 = self.enc0_b(self.enc0_a(h0))

        h1 = self.down1_proj(periodic_downsample_2x(h0))
        h1 = self.enc1_b(self.enc1_a(h1))

        h2 = self.down2_proj(periodic_downsample_2x(h1))
        h2 = self.mid_b(self.mid_a(h2))

        u1 = periodic_upsample_2x(h2)
        d1 = self.dec1(torch.cat([u1, h1], dim=1))

        u0_up = periodic_upsample_2x(d1)
        d0 = self.dec0(torch.cat([u0_up, h0], dim=1))
        return self.project(d0).squeeze(1)
