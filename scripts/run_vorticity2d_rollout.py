"""JCP Reinforcement 2 runner: Zero-shot 5x long-horizon autoregressive rollout (t in [0, 5], 21 snapshots)
of frozen Stage B TimeFNO2d checkpoints on 60 fresh 2D Kolmogorov vorticity Navier-Stokes trajectories.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from filelock import FileLock
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_incremental_modal import committed
from scripts.run_public_ridge_residual import locked_json
from scripts.run_vorticity2d_experiment import predict_grid_2d, rel_l2_2d
from src.public_benchmark import atomic_json, file_hash
from src.vorticity2d_fno import (
    TimeFNO2d,
    downsample_spectral_2d,
    enstrophy_np,
    radial_kinetic_energy_spectrum_np,
    sample_initial_vorticity,
    solve_vorticity_trajectories,
    vorticity_to_velocity_np,
)

OUT = ROOT / "results/vorticity2d_rollout_v1"
DATA_DIR = ROOT / "external_data/vorticity2d_rollout_v1"
PARENT_OUT = ROOT / "results/vorticity2d_fno_v1"

ROLLOUT_STEPS = 5
SUB_TIMES = [0.25, 0.5, 0.75, 1.0]
FULL_TIMES = [0.0] + [float(s + tau) for s in range(ROLLOUT_STEPS) for tau in SUB_TIMES]  # 21 times: 0.00 .. 5.00
CYCLE_END_COLS = [4, 8, 12, 16, 20]  # t = 1.0, 2.0, 3.0, 4.0, 5.0
FUTURE_COLS = list(range(1, 21))

QA_IDS = list(range(600000, 600004))
ROLLOUT_TEST_IDS = list(range(630000, 630060))


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_plan():
    parent_plan = read(PARENT_OUT / "plan.json")
    checkpoint_hashes = {}
    for arm_name in parent_plan["arms"]:
        checkpoint_hashes[arm_name] = [
            file_hash(PARENT_OUT / f"{arm_name}_s{s}/checkpoints/final.pt")
            for s in parent_plan["seeds"]
        ]
    sources = {
        name: file_hash(ROOT / name)
        for name in (
            "src/vorticity2d_fno.py",
            "scripts/run_vorticity2d_experiment.py",
            "scripts/run_vorticity2d_rollout.py",
            "tests/test_vorticity2d_rollout.py",
            "docs/VORTICITY2D_ROLLOUT_V1.md",
        )
    }
    return dict(
        version="vorticity2d_rollout_v1",
        mode="zero_shot_frozen_checkpoint_autoregressive_rollout",
        source=sources,
        parent_plan_sha256=file_hash(PARENT_OUT / "plan.json"),
        frozen_checkpoint_sha256=checkpoint_hashes,
        pde="vorticity_navier_stokes_2d_kolmogorov",
        diffusion=1e-3,
        forcing_amplitude=0.1,
        fine_solver_nx=128,
        target_nx=64,
        solver_dt=2e-3,
        rollout_cycles=ROLLOUT_STEPS,
        sub_times=SUB_TIMES,
        full_times=FULL_TIMES,
        cycle_end_columns=CYCLE_END_COLS,
        future_columns=FUTURE_COLS,
        qa_ids=QA_IDS,
        rollout_confirmation_ids=ROLLOUT_TEST_IDS,
        seeds=parent_plan["seeds"],
        width=parent_plan["width"],
        modes=parent_plan["modes"],
        layers=parent_plan["layers"],
        arms={k: dict(hard_ic=bool(v["hard_ic"])) for k, v in parent_plan["arms"].items()},
        primary_contrasts=[
            ["soft_pde_low_minus_soft_curv_full", "soft_pde_low", "soft_curv_full"],
            ["soft_band_split_minus_soft_curv_full", "soft_band_split_2d", "soft_curv_full"],
            ["soft_band_split_minus_soft_pde_low", "soft_band_split_2d", "soft_pde_low"],
            ["band_split_dynamic_minus_soft_curv_full", "band_split_dynamic_2d", "soft_curv_full"],
            ["band_split_dynamic_minus_soft_pde_low", "band_split_dynamic_2d", "soft_pde_low"],
            ["band_split_dynamic_minus_soft_band_split", "band_split_dynamic_2d", "soft_band_split_2d"],
            ["band_split_dynamic_minus_hard_ic_data_only", "band_split_dynamic_2d", "hard_ic_data_only"],
        ],
        bootstrap_seed=2026120844,
        bootstrap_replicates=10000,
    )


def autoregressive_rollout_2d(
    model: TimeFNO2d,
    w0_raw: np.ndarray,
    norm: dict,
    scale: float,
    hard_ic: bool,
    rollout_cycles: int,
    sub_times: list[float],
    device: torch.device,
    batch_size: int = 12,
    tau: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Perform multi-step continuous-time autoregressive rollout over [0, rollout_cycles].

    Returns:
      traj_pred: shape (N, 1 + rollout_cycles * len(sub_times), Nx, Ny)
      mean_stitch_jump_rel_l2: mean ||G(w^{(s)}, 0) - w^{(s)}||_2 / ||w^{(s)}||_2 across cycle handoffs
    """
    model.eval()
    n_cases, nx, ny = w0_raw.shape
    n_sub = len(sub_times)
    traj = np.empty((n_cases, 1 + rollout_cycles * n_sub, nx, ny), dtype=np.float64)
    traj[:, 0] = w0_raw

    sub_t = torch.tensor(np.array(sub_times, dtype=np.float32), dtype=torch.float32, device=device)
    zero_t = torch.zeros(1, dtype=torch.float32, device=device)
    curr_w = w0_raw.copy()
    jump_ratios = []

    with torch.no_grad():
        for cycle in range(rollout_cycles):
            wn = torch.tensor((curr_w - norm["mean"]) / norm["std"], dtype=torch.float32, device=device)
            wp = torch.tensor(curr_w, dtype=torch.float32, device=device)

            # Measure boundary stitch continuity at tau = 0 of the current cycle
            z_preds = [
                predict_grid_2d(model, bn, bp, zero_t, scale, hard_ic, tau)[:, 0]
                for bn, bp in zip(wn.split(batch_size), wp.split(batch_size))
            ]
            w_at_zero = torch.cat(z_preds, dim=0).cpu().numpy().astype(np.float64)
            num = np.linalg.norm((w_at_zero - curr_w).reshape(n_cases, -1), axis=-1)
            den = np.maximum(np.linalg.norm(curr_w.reshape(n_cases, -1), axis=-1), 1e-12)
            jump_ratios.append(float((num / den).mean()))

            # Advance across sub_times in (0, 1]
            c_preds = [
                predict_grid_2d(model, bn, bp, sub_t, scale, hard_ic, tau)
                for bn, bp in zip(wn.split(batch_size), wp.split(batch_size))
            ]
            c_np = torch.cat(c_preds, dim=0).cpu().numpy().astype(np.float64)
            col_start = 1 + cycle * n_sub
            traj[:, col_start : col_start + n_sub] = c_np
            curr_w = c_np[:, -1].copy()

    return traj, float(np.mean(jump_ratios))


def run_qa_and_generate_rollout_cohort(plan: dict):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    qa_path = OUT / "solver_qa_rollout.json"
    times = plan["full_times"]
    if not qa_path.exists():
        w0_64 = sample_initial_vorticity(plan["qa_ids"], nx=64)
        w0_128 = sample_initial_vorticity(plan["qa_ids"], nx=128)
        np.testing.assert_allclose(downsample_spectral_2d(w0_128, 64), w0_64, atol=1e-13, rtol=1e-13)

        sol_64_dt1 = solve_vorticity_trajectories(w0_64, times, nu=plan["diffusion"], dt=1e-3, forcing_amp=plan["forcing_amplitude"])
        sol_128_dt2 = downsample_spectral_2d(
            solve_vorticity_trajectories(w0_128, times, nu=plan["diffusion"], dt=2e-3, forcing_amp=plan["forcing_amplitude"]), 64
        )
        sol_128_dt1 = downsample_spectral_2d(
            solve_vorticity_trajectories(w0_128, times, nu=plan["diffusion"], dt=1e-3, forcing_amp=plan["forcing_amplitude"]), 64
        )
        n_q, n_t = len(plan["qa_ids"]), len(times)
        denom = np.maximum(np.linalg.norm(sol_128_dt1.reshape(n_q, n_t, -1), axis=-1), 1e-12)
        dt_err = float(np.max(np.linalg.norm((sol_128_dt2 - sol_128_dt1).reshape(n_q, n_t, -1), axis=-1) / denom))
        dx_err = float(np.max(np.linalg.norm((sol_64_dt1 - sol_128_dt1).reshape(n_q, n_t, -1), axis=-1) / denom))
        if dt_err > 1e-4 or dx_err > 2e-2:
            raise ValueError(f"Long-horizon 2D solver QA failed: dt_err={dt_err}, dx_err={dx_err}")
        qa_rec = dict(
            qa_ids=plan["qa_ids"],
            horizon_t_max=times[-1],
            snapshots=n_t,
            max_relative_time_refinement_128=dt_err,
            max_relative_space_64_vs_128=dx_err,
            status="passed",
        )
        atomic_json(qa_path, qa_rec)
        print("LONG-HORIZON 2D SOLVER QA PASSED:", qa_rec, flush=True)

    npz_path = DATA_DIR / f"rollout_test_{len(plan['rollout_confirmation_ids'])}.npz"
    if not npz_path.exists():
        ids = plan["rollout_confirmation_ids"]
        print(f"Generating 2D long-horizon rollout cohort ({len(ids)} cases, t in [0, 5], 128x128 -> 64x64)...", flush=True)
        t0 = time.perf_counter()
        chunks = []
        for start in range(0, len(ids), 15):
            sub_ids = ids[start : start + 15]
            w0_fine = sample_initial_vorticity(sub_ids, nx=plan["fine_solver_nx"])
            traj_fine = solve_vorticity_trajectories(
                w0_fine, times, nu=plan["diffusion"], dt=plan["solver_dt"], forcing_amp=plan["forcing_amplitude"]
            )
            chunks.append(downsample_spectral_2d(traj_fine, plan["target_nx"]).astype(np.float32))
        y = np.concatenate(chunks, axis=0)
        tmp = npz_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ids=np.array(ids, dtype=np.int64), x=y[:, 0], y=y, times=np.array(times))
        tmp.replace(npz_path)
        print(f"Saved {npz_path.name} in {time.perf_counter() - t0:.1f}s", flush=True)

    with np.load(npz_path, allow_pickle=False) as d:
        return dict(
            ids=d["ids"].tolist(),
            x=d["x"].astype(np.float64),
            y=d["y"].astype(np.float64),
            times=d["times"].astype(np.float64),
            sha256=file_hash(npz_path),
        )


def score_rollout_predictions(pred: np.ndarray, truth: np.ndarray, stitch_jump: float, future_cols: list[int], cycle_cols: list[int]):
    w_err = rel_l2_2d(pred, truth)  # (N, 21)

    up, vp = vorticity_to_velocity_np(pred[:, future_cols])
    ut, vt = vorticity_to_velocity_np(truth[:, future_cols])
    vel_diff = np.sqrt(np.sum((up - ut) ** 2 + (vp - vt) ** 2, axis=(-2, -1)))
    vel_den = np.maximum(np.sqrt(np.sum(ut ** 2 + vt ** 2, axis=(-2, -1))), 1e-12)
    vel_rel_arr = vel_diff / vel_den  # (N, 20)

    spec_p = radial_kinetic_energy_spectrum_np(pred[:, future_cols], k_max=24)
    spec_t = radial_kinetic_energy_spectrum_np(truth[:, future_cols], k_max=24)
    log_diff = np.abs(np.log10(spec_p + 1e-14) - np.log10(spec_t + 1e-14))  # (N, 20, 24)

    ens_p = enstrophy_np(pred)
    ens_t = enstrophy_np(truth)
    ens_mae = np.abs(ens_p - ens_t)  # (N, 21)

    return dict(
        mean_20step_vorticity_rel_l2=float(w_err[:, future_cols].mean()),
        terminal_t5_vorticity_rel_l2=float(w_err[:, -1].mean()),
        cycle_vorticity_rel_l2=[float(w_err[:, c].mean()) for c in cycle_cols],
        per_case_mean_vorticity=w_err[:, future_cols].mean(axis=1),
        per_case_t5_vorticity=w_err[:, -1],
        mean_20step_velocity_rel_l2=float(vel_rel_arr.mean()),
        terminal_t5_velocity_rel_l2=float(vel_rel_arr[:, -1].mean()),
        spectrum_log10_mae_mean_k1_24=float(log_diff.mean()),
        spectrum_log10_mae_mean_high_k9_24=float(log_diff[..., 8:].mean()),
        spectrum_log10_mae_t5_high_k9_24=float(log_diff[:, -1, 8:].mean()),
        per_case_t5_spec_high=log_diff[:, -1, 8:].mean(axis=-1),
        enstrophy_mae_21times=float(ens_mae.mean()),
        enstrophy_mae_t5=float(ens_mae[:, -1].mean()),
        stitch_jump_rel_l2=float(stitch_jump),
    )


def bootstrap_ci(delta: np.ndarray, seed: int, replicates: int = 10000, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(replicates, len(delta)))
    draws = delta[idx].mean(axis=1)
    lo, hi = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0])
    return [float(lo), float(hi)]


def run(plan: dict):
    committed(OUT / "plan.json")
    for name, expected in plan["source"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Sealed rollout source changed: {name}")
    for arm_name, hashes in plan["frozen_checkpoint_sha256"].items():
        for seed, expected_h in zip(plan["seeds"], hashes):
            cp_file = PARENT_OUT / f"{arm_name}_s{seed}/checkpoints/final.pt"
            if file_hash(cp_file) != expected_h:
                raise ValueError(f"Frozen 2D checkpoint mutated: {cp_file}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cohort = run_qa_and_generate_rollout_cohort(plan)
    w0_test = cohort["x"]
    y_test = cohort["y"]

    arm_summaries = {}
    case_mean_vort = {}
    case_t5_vort = {}
    case_t5_spec = {}

    for arm_name, arm_spec in plan["arms"].items():
        seed_rows = []
        for seed in plan["seeds"]:
            cp = torch.load(PARENT_OUT / f"{arm_name}_s{seed}/checkpoints/final.pt", map_location="cpu", weights_only=False)
            model = TimeFNO2d(plan["width"], plan["modes"], plan["layers"]).to(device)
            model.load_state_dict(cp["model"])
            norm, scale = cp["normalization"], float(cp["scale"])
            pred_traj, jump = autoregressive_rollout_2d(
                model, w0_test, norm, scale, hard_ic=bool(arm_spec["hard_ic"]),
                rollout_cycles=plan["rollout_cycles"], sub_times=plan["sub_times"], device=device,
            )
            m = score_rollout_predictions(pred_traj, y_test, jump, plan["future_columns"], plan["cycle_end_columns"])
            seed_rows.append(m)

        case_mean_vort[arm_name] = np.mean([r["per_case_mean_vorticity"] for r in seed_rows], axis=0)
        case_t5_vort[arm_name] = np.mean([r["per_case_t5_vorticity"] for r in seed_rows], axis=0)
        case_t5_spec[arm_name] = np.mean([r["per_case_t5_spec_high"] for r in seed_rows], axis=0)

        scalar_keys = [
            "mean_20step_vorticity_rel_l2",
            "terminal_t5_vorticity_rel_l2",
            "mean_20step_velocity_rel_l2",
            "terminal_t5_velocity_rel_l2",
            "spectrum_log10_mae_mean_k1_24",
            "spectrum_log10_mae_mean_high_k9_24",
            "spectrum_log10_mae_t5_high_k9_24",
            "enstrophy_mae_21times",
            "enstrophy_mae_t5",
            "stitch_jump_rel_l2",
        ]
        arm_summaries[arm_name] = {k: float(np.mean([r[k] for r in seed_rows])) for k in scalar_keys}
        arm_summaries[arm_name]["cycle_vorticity_t1_to_t5"] = [
            float(v) for v in np.mean([r["cycle_vorticity_rel_l2"] for r in seed_rows], axis=0)
        ]
        arm_summaries[arm_name]["per_seed_mean_20step_vorticity"] = [
            float(r["mean_20step_vorticity_rel_l2"]) for r in seed_rows
        ]

    contrasts = {}
    for offset, (cname, left, right) in enumerate(plan["primary_contrasts"]):
        dm = case_mean_vort[left] - case_mean_vort[right]
        dt5 = case_t5_vort[left] - case_t5_vort[right]
        ds5 = case_t5_spec[left] - case_t5_spec[right]
        contrasts[cname] = dict(
            left=left,
            right=right,
            mean_20step_vorticity_diff=float(dm.mean()),
            mean_20step_relative_gain=float(-dm.mean() / case_mean_vort[right].mean()),
            mean_20step_ci95=bootstrap_ci(dm, plan["bootstrap_seed"] + offset, plan["bootstrap_replicates"]),
            terminal_t5_vorticity_diff=float(dt5.mean()),
            terminal_t5_relative_gain=float(-dt5.mean() / case_t5_vort[right].mean()),
            terminal_t5_ci95=bootstrap_ci(dt5, plan["bootstrap_seed"] + 100 + offset, plan["bootstrap_replicates"]),
            terminal_t5_high_spec_diff=float(ds5.mean()),
            terminal_t5_high_spec_ci95=bootstrap_ci(ds5, plan["bootstrap_seed"] + 200 + offset, plan["bootstrap_replicates"]),
        )

    summary = dict(
        plan_sha256=file_hash(OUT / "plan.json"),
        solver_qa=read(OUT / "solver_qa_rollout.json"),
        rollout_data_sha256=cohort["sha256"],
        rollout_trajectories=len(w0_test),
        horizon_t_max=5.0,
        arms=arm_summaries,
        contrasts=contrasts,
        confirmation_consumed=True,
    )
    atomic_json(OUT / "summary.json", summary)
    print("JCP REINFORCEMENT 2 (2D ROLLOUT) SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "qa", "run"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "rollout.lock"), timeout=0):
        p = make_plan()
        locked_json(OUT / "plan.json", p)
        if args.stage == "qa":
            run_qa_and_generate_rollout_cohort(p)
        elif args.stage == "run":
            run(p)
