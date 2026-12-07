"""Unit tests for PeriodicTimeUNet1d parameter count, periodicity, JVP, and double-backward AD."""
from __future__ import annotations

import unittest
import torch
from src.filtered_hard_ic_fno import generalized_band_split_terms, generalized_ic_time_fields
from src.time_unet1d import PeriodicTimeUNet1d


class TestPeriodicTimeUNet1d(unittest.TestCase):
    def test_zero_init_and_parameter_budget(self):
        model = PeriodicTimeUNet1d(base_channels=16, length=2.0)
        n_params = sum(p.numel() for p in model.parameters())
        # Matched within ~3% of PositionTimeFNO1d (34,209 real parameters)
        self.assertGreaterEqual(n_params, 32000)
        self.assertLessEqual(n_params, 38000)

        coords = torch.arange(64, dtype=torch.float32) * (2.0 / 64.0)
        u0 = torch.randn(2, 64)
        out = model(u0, torch.tensor([0.1, 0.4]), coords)
        self.assertEqual(tuple(out.shape), (2, 64))
        self.assertEqual(float(out.detach().abs().max()), 0.0)

    def test_periodic_shift_equivariance_for_dyadic_multiples(self):
        torch.manual_seed(23)
        model = PeriodicTimeUNet1d(base_channels=16, length=2.0)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.04 * torch.randn_like(p))
        coords = torch.arange(64, dtype=torch.float32) * (2.0 / 64.0)
        u0 = torch.sin(torch.pi * coords)[None, :] + 0.3 * torch.cos(3.0 * torch.pi * coords)[None, :]
        t = torch.tensor([0.25])

        y_orig = model(u0, t, coords)
        y_shift = model(torch.roll(u0, shifts=8, dims=-1), t, torch.roll(coords, shifts=8, dims=-1))
        torch.testing.assert_close(torch.roll(y_orig, shifts=8, dims=-1), y_shift, atol=1e-5, rtol=1e-5)

    def test_jvp_and_double_backward_pde_gradient(self):
        torch.manual_seed(31)
        model = PeriodicTimeUNet1d(base_channels=8, length=2.0)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.05 * torch.randn_like(p))
        coords = torch.arange(64, dtype=torch.float32) * (2.0 / 64.0)
        u0 = torch.randn(3, 64)
        u0_norm = (u0 - u0.mean()) / u0.std()
        t = torch.tensor([0.1, 0.25, 0.4], dtype=torch.float32)

        _, ut_jvp = generalized_ic_time_fields(
            model, u0_norm, u0, t, coords, scale=0.6, ansatz_kind="naive_hard_tanh", tau=0.5, create_graph=False
        )
        h = 1e-3
        with torch.no_grad():
            from src.filtered_hard_ic_fno import generalized_ic_forward
            fp = generalized_ic_forward(model, u0_norm, u0, t + h, coords, 0.6, "naive_hard_tanh", 0.5)
            fm = generalized_ic_forward(model, u0_norm, u0, t - h, coords, 0.6, "naive_hard_tanh", 0.5)
            ut_fd = (fp - fm) / (2.0 * h)
        torch.testing.assert_close(ut_jvp, ut_fd, atol=2e-3, rtol=2e-3)

        cfg = dict(
            pde="allen_cahn",
            ansatz_kind="naive_hard_tanh",
            tau=0.5,
            diffusion=0.01,
            reaction=5.0,
            resolved_max_mode=16,
            length=2.0,
            time_upper=0.5,
        )
        terms = generalized_band_split_terms(model, u0_norm, u0, t, coords, scale=0.6, c=cfg)
        loss = terms["pde_low"] + 0.3 * terms["curv_tail"]
        loss.backward()
        grad_sq = sum(float(p.grad.square().sum()) for p in model.parameters() if p.grad is not None)
        self.assertGreater(grad_sq, 0.0)


if __name__ == "__main__":
    unittest.main()
