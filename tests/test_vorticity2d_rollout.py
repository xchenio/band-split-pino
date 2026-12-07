"""Unit tests for 2D multi-step autoregressive rollout mechanics and semigroup consistency."""
from __future__ import annotations

import unittest
import numpy as np
import torch
from scripts.run_vorticity2d_rollout import autoregressive_rollout_2d
from src.vorticity2d_fno import TimeFNO2d, sample_initial_vorticity, solve_vorticity_trajectories


class TestVorticity2dRollout(unittest.TestCase):
    def test_autonomous_solver_semigroup_composition(self):
        w0 = sample_initial_vorticity([600010], nx=32)
        direct = solve_vorticity_trajectories(w0, [0.0, 0.5, 1.0], nu=1e-3, dt=2e-3)
        step1 = solve_vorticity_trajectories(w0, [0.0, 0.5], nu=1e-3, dt=2e-3)
        step2 = solve_vorticity_trajectories(step1[:, -1], [0.0, 0.5], nu=1e-3, dt=2e-3)
        np.testing.assert_allclose(step2[:, -1], direct[:, -1], atol=1e-12, rtol=1e-12)

    def test_hard_ic_rollout_has_zero_stitch_jump_vs_soft_ic_jump(self):
        torch.manual_seed(9)
        model = TimeFNO2d(width=8, modes=4, layers=2)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.03 * torch.randn_like(p))
        w0 = sample_initial_vorticity([600011, 600012], nx=16)
        norm = dict(mean=0.0, std=1.0)

        traj_hard, jump_hard = autoregressive_rollout_2d(
            model, w0, norm, scale=0.8, hard_ic=True,
            rollout_cycles=3, sub_times=[0.5, 1.0], device=torch.device("cpu"),
        )
        self.assertEqual(traj_hard.shape, (2, 7, 16, 16))
        self.assertLess(jump_hard, 1e-7)
        np.testing.assert_allclose(traj_hard[:, 0], w0, atol=0.0, rtol=0.0)

        traj_soft, jump_soft = autoregressive_rollout_2d(
            model, w0, norm, scale=0.8, hard_ic=False,
            rollout_cycles=3, sub_times=[0.5, 1.0], device=torch.device("cpu"),
        )
        self.assertEqual(traj_soft.shape, (2, 7, 16, 16))
        self.assertGreater(jump_soft, 1e-3)


if __name__ == "__main__":
    unittest.main()
