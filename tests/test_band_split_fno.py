"""Unit tests for Stage C Band-Split Dynamic PINO components."""
import unittest
import torch
from src.band_split_fno import (
    band_split_terms,
    ema_multiplier_update,
    full_curvature_energy,
    hard_ic_forward,
    hard_ic_time_fields,
    make_backbone,
    tail_curvature_energy,
)
from src.time_fno import coefficient_energy


class BandSplitFNOTests(unittest.TestCase):
    def test_exact_hard_ic_at_t0_and_nonzero_initial_velocity_gradient(self):
        torch.manual_seed(0)
        cfg = dict(width=16, modes=16, layers=4, position="periodic", length=2.0,
                   position_center=1.0, position_scale=0.5)
        model = make_backbone(cfg)
        # Perturb final projection so network output at t=0 is non-zero
        with torch.no_grad():
            model.project[-1].weight.normal_(0.0, 0.1)
            model.project[-1].bias.fill_(0.25)

        coords = torch.arange(64, dtype=torch.float32) * (2.0 / 64.0)
        u0_phys = torch.sin(torch.pi * coords)[None].repeat(3, 1)
        u0_norm = (u0_phys - u0_phys.mean()) / u0_phys.std()
        t0 = torch.zeros(3, dtype=torch.float32)

        pred_t0 = hard_ic_forward(model, u0_norm, u0_phys, t0, coords, scale=0.8, tau=0.5)
        torch.testing.assert_close(pred_t0, u0_phys, atol=1e-7, rtol=0.0)

        u, ut = hard_ic_time_fields(model, u0_norm, u0_phys, t0, coords, scale=0.8, tau=0.5)
        torch.testing.assert_close(u, u0_phys, atol=1e-7, rtol=0.0)
        # At t=0, d/dt tanh(t/tau) = 1/tau, so ut = (scale / tau) * model(u0_norm, 0, x) != 0
        expected_ut = (0.8 / 0.5) * model(u0_norm, t0, coords)
        torch.testing.assert_close(ut, expected_ut, atol=1e-6, rtol=1e-5)
        loss = ut.square().mean()
        loss.backward()
        self.assertGreater(float(model.project[-1].weight.grad.norm()), 0.0)

    def test_orthogonal_parseval_curvature_split_identity(self):
        torch.manual_seed(7)
        n = 128
        band = 16
        length = 2.0
        u = torch.randn(5, n, dtype=torch.float64)
        uf_low = torch.fft.rfft(u, norm="forward")[..., : band + 1]
        k_low = torch.arange(band + 1, dtype=torch.float64) * (2.0 * torch.pi / length)
        e_low = coefficient_energy(-k_low.square() * uf_low)
        e_tail = tail_curvature_energy(u, band, length=length)
        e_full = full_curvature_energy(u, length=length)
        torch.testing.assert_close(e_low + e_tail, e_full, atol=1e-11, rtol=1e-12)

    def test_tail_curvature_zero_on_low_band_signal_and_ema_clamp(self):
        n = 128
        band = 16
        length = 1.0
        x = torch.arange(n, dtype=torch.float64) / n
        u_low = torch.cos(2 * torch.pi * 5 * x) + 0.3 * torch.sin(2 * torch.pi * 16 * x)
        self.assertLess(float(tail_curvature_energy(u_low[None], band, length=length)), 1e-19)

        cfg = dict(width=8, modes=8, layers=2, pde="burgers", diffusion=0.001 / torch.pi,
                   resolved_max_mode=8, length=1.0, time_upper=1.0, tau=1.0)
        model = make_backbone(cfg)
        u_low_f = u_low.float()
        x_f = x.float()
        terms = band_split_terms(
            model, u_low_f[None], u_low_f[None], torch.tensor([0.2], dtype=torch.float32), x_f, 1.0, cfg
        )
        self.assertTrue(all(torch.isfinite(v) for v in terms.values()))

        # EMA clamping test
        m = ema_multiplier_update(
            current_mult=1.0, data_grad_norm=100.0, pen_grad_norm=1.0,
            target_rho=1.0, initial_unit_weight=2.0, ema_decay=0.5, min_factor=0.25, max_factor=4.0
        )
        # clamped_unit = min(8.0, 100.0) = 8.0 -> target_mult = 8.0 -> 0.5*1 + 0.5*8 = 4.5
        self.assertAlmostEqual(m, 4.5, places=12)


if __name__ == "__main__":
    unittest.main()
