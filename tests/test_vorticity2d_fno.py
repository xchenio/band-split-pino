"""Unit tests for Stage B 2D vorticity Navier-Stokes pseudospectral solver, TimeFNO2d, and 2D Parseval identities."""
import unittest
import numpy as np
import torch
from src.vorticity2d_fno import (
    TimeFNO2d,
    dealiased_advection_2d_torch,
    enstrophy_np,
    kolmogorov_forcing,
    predict_field_2d,
    radial_kinetic_energy_spectrum_np,
    sample_initial_vorticity,
    solve_vorticity_trajectories,
    vorticity_penalties_2d,
    vorticity_to_velocity_np,
)


class Vorticity2DFNOTests(unittest.TestCase):
    def test_exact_taylor_green_decay_and_divergence_free_velocity(self):
        # Single mode w(t,x,y) = cos(2pi x) cos(2pi y) exp(-8 pi^2 nu t) has u . grad w == 0 identically!
        nx = 32
        nu = 0.005
        coords = np.arange(nx, dtype=np.float64) / nx
        x, y = np.meshgrid(coords, coords, indexing="ij")
        w0 = (np.cos(2 * np.pi * x) * np.cos(2 * np.pi * y))[None, :, :]
        times = [0.0, 0.25, 0.5]
        traj = solve_vorticity_trajectories(w0, times, nu=nu, dt=0.005, forcing_amp=0.0)
        for idx, t in enumerate(times):
            exact = w0[0] * np.exp(-8.0 * (np.pi ** 2) * nu * t)
            np.testing.assert_allclose(traj[0, idx], exact, atol=1e-11, rtol=1e-10)

        # Check div(u) == 0 on random field
        w_rand = sample_initial_vorticity([42], nx=32)
        u, v = vorticity_to_velocity_np(w_rand)
        kx = 2 * np.pi * np.fft.fftfreq(32, d=1.0 / 32)[:, None]
        ky = 2 * np.pi * np.fft.rfftfreq(32, d=1.0 / 32)[None, :]
        div = np.fft.irfft2(1j * kx * np.fft.rfft2(u) + 1j * ky * np.fft.rfft2(v), s=(32, 32))
        self.assertLess(float(np.max(np.abs(div))), 1e-13)

    def test_parseval_energy_spectrum_and_2d_band_split_orthogonality(self):
        w = sample_initial_vorticity([101, 102], nx=32)
        u, v = vorticity_to_velocity_np(w)
        ke_phys = 0.5 * np.mean(u * u + v * v, axis=(-2, -1))
        spec = radial_kinetic_energy_spectrum_np(w, k_max=15)
        np.testing.assert_allclose(spec.sum(axis=-1), ke_phys, rtol=1e-12, atol=1e-13)
        self.assertTrue(np.all(enstrophy_np(w) > 0))

        # Torch 2D Hard-IC and orthogonal curvature decomposition
        torch.manual_seed(0)
        model = TimeFNO2d(width=8, modes=4, layers=2)
        with torch.no_grad():
            model.project[-1].weight.normal_(0.0, 0.05)
        w0_t = torch.tensor(w, dtype=torch.float32)
        t0 = torch.zeros(2, dtype=torch.float32)
        p0 = predict_field_2d(model, w0_t, w0_t, t0, scale=1.0, hard_ic=True, tau=1.0)
        torch.testing.assert_close(p0, w0_t, atol=1e-7, rtol=0.0)

        f_spec = torch.fft.fft2(torch.tensor(kolmogorov_forcing(32), dtype=torch.float32), norm="forward")
        cfg = dict(diffusion=1e-3, resolved_max_mode=4, length=1.0, time_upper=1.0, hard_ic=True, tau=1.0)
        pens = vorticity_penalties_2d(
            model, w0_t, w0_t, torch.tensor([0.2, 0.4], dtype=torch.float32), f_spec, scale=1.0, c=cfg
        )
        torch.testing.assert_close(pens["curv_low"] + pens["curv_tail"], pens["curv_full"], atol=1e-3, rtol=1e-5)

        # Dealiased advection preserves zero mean and vanishes on single Taylor-Green mode
        coords = torch.arange(32, dtype=torch.float64) / 32.0
        gx, gy = torch.meshgrid(coords, coords, indexing="ij")
        tg = (torch.cos(2 * torch.pi * gx) * torch.cos(2 * torch.pi * gy))[None]
        adv_tg = dealiased_advection_2d_torch(tg)
        self.assertLess(float(adv_tg.abs().max()), 1e-13)


if __name__ == "__main__":
    unittest.main()
