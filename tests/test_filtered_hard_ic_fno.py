"""Unit tests for generalized Hard-IC / Convex Relaxation Hard-IC operator family."""
from __future__ import annotations

import unittest
import torch
from src.filtered_hard_ic_fno import (
    ansatz_weights,
    generalized_band_split_terms,
    generalized_ic_forward,
    generalized_ic_predict_grid,
    generalized_ic_time_fields,
)
from src.time_fno import TimeFNO1d


class TestFilteredHardICFNO(unittest.TestCase):
    def _random_nonzero_model(self):
        torch.manual_seed(17)
        model = TimeFNO1d(width=8, modes=8, layers=2)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.05 * torch.randn_like(p))
        return model

    def test_exact_t0_identity_across_hard_ic_families(self):
        model = self._random_nonzero_model()
        coords = torch.linspace(0.0, 1.0, 65)[:-1]
        u0_phys = 0.4 + torch.sin(2.0 * torch.pi * coords)[None, :] + 0.3 * torch.cos(10.0 * torch.pi * coords)[None, :]
        u0_norm = (u0_phys - u0_phys.mean()) / u0_phys.std()
        t0 = torch.zeros(1)

        for kind in ("naive_hard_tanh", "fast_gate_hard_exp", "convex_relax_hard"):
            pred0 = generalized_ic_forward(model, u0_norm, u0_phys, t0, coords, scale=0.8, ansatz_kind=kind, tau=0.05)
            self.assertEqual(float((pred0 - u0_phys).detach().abs().max()), 0.0, msg=f"t=0 violation for {kind}")

        # Soft-IC with nonzero final layer must NOT equal u0_phys at t=0
        pred_soft0 = generalized_ic_forward(model, u0_norm, u0_phys, t0, coords, scale=0.8, ansatz_kind="soft", tau=0.05)
        self.assertGreater(float((pred_soft0 - u0_phys).detach().abs().max()), 1e-3)

    def test_partition_of_unity_and_steady_state_preservation(self):
        times = torch.tensor([0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0], dtype=torch.float64)
        alpha, one_minus_alpha, beta = ansatz_weights(times, ansatz_kind="convex_relax_hard", tau=0.05)
        torch.testing.assert_close(alpha + beta, torch.ones_like(times), atol=1e-15, rtol=1e-15)
        torch.testing.assert_close(one_minus_alpha, beta, atol=0.0, rtol=0.0)
        self.assertEqual(float(alpha[0]), 1.0)
        self.assertEqual(float(beta[0]), 0.0)
        self.assertLess(float(alpha[-1]), 1e-8)

    def test_jvp_time_derivative_matches_fourth_order_finite_difference(self):
        model = self._random_nonzero_model()
        coords = torch.linspace(0.0, 1.0, 65)[:-1]
        u0_phys = torch.stack([
            torch.sin(2.0 * torch.pi * coords) + 0.2,
            torch.cos(4.0 * torch.pi * coords) - 0.1,
        ])
        u0_norm = (u0_phys - u0_phys.mean()) / u0_phys.std()
        t = torch.tensor([0.04, 0.22], dtype=torch.float32)
        h = 1e-3

        for kind in ("soft", "naive_hard_tanh", "fast_gate_hard_exp", "convex_relax_hard"):
            _, ut_jvp = generalized_ic_time_fields(
                model, u0_norm, u0_phys, t, coords, scale=0.75, ansatz_kind=kind, tau=0.05, create_graph=False
            )
            with torch.no_grad():
                fm2 = generalized_ic_forward(model, u0_norm, u0_phys, t - 2 * h, coords, 0.75, kind, 0.05)
                fm1 = generalized_ic_forward(model, u0_norm, u0_phys, t - h, coords, 0.75, kind, 0.05)
                fp1 = generalized_ic_forward(model, u0_norm, u0_phys, t + h, coords, 0.75, kind, 0.05)
                fp2 = generalized_ic_forward(model, u0_norm, u0_phys, t + 2 * h, coords, 0.75, kind, 0.05)
                ut_fd = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h)
            torch.testing.assert_close(ut_jvp, ut_fd, atol=2e-3, rtol=2e-3)

    def test_parseval_orthogonality_and_grid_prediction(self):
        model = self._random_nonzero_model()
        coords = torch.linspace(0.0, 1.0, 65)[:-1]
        u0_phys = torch.randn(3, 64)
        u0_norm = (u0_phys - u0_phys.mean()) / u0_phys.std()
        times = torch.tensor([0.1, 0.3, 0.8])
        cfg = dict(
            pde="burgers",
            ansatz_kind="convex_relax_hard",
            tau=0.05,
            diffusion=0.001 / 3.141592653589793,
            resolved_max_mode=8,
            length=1.0,
            time_upper=1.0,
        )
        terms = generalized_band_split_terms(model, u0_norm, u0_phys, times, coords, scale=0.9, c=cfg)
        torch.testing.assert_close(terms["curv_low"] + terms["curv_tail"], terms["curv_full"], atol=1e-4, rtol=1e-4)

        grid_pred = generalized_ic_predict_grid(
            model, u0_norm, u0_phys, torch.tensor([0.0, 0.1, 0.5, 1.0]), coords, 0.9, "convex_relax_hard", 0.05
        )
        self.assertEqual(tuple(grid_pred.shape), (3, 4, 64))
        torch.testing.assert_close(grid_pred[:, 0], u0_phys, atol=0.0, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
