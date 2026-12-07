"""Post-training evaluator for sealed JCP Reinforcement 1 (burgers_filtered_hard_ic_v1).

Verifies the committed plan.json and all 27 frozen trained checkpoints without modifying
any sealed training file, fixes the PDEBench HDF5 t-coordinate slicing to the exact
101-timestamp continuous-time horizon t in [0.00, 1.00] (indices 0..100, dt=0.01;
unseen early-shock transient t in [0.01, 0.09] = indices 1..9), and writes summary.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.field_derivative_diagnostics import band_errors
from scripts.physics_token_core import trajectory_errors
from scripts.run_burgers_filtered_hard_ic import (
    OUT,
    bootstrap_ci,
    load_val200_dense201,
    predict_generalized_checkpoint,
    predict_historical_soft_checkpoint,
    read,
)
from scripts.run_incremental_modal import committed
from scripts.run_physics_token import load_data as load_burgers_dev
from src.public_benchmark import atomic_json, file_hash


def score_frozen_study():
    plan_path = OUT / "plan.json"
    committed(plan_path)
    plan = read(plan_path)
    for name, expected in plan["source"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Sealed source changed: {name}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arrays, _ = load_burgers_dev(read(ROOT / "results/physics_token_v1/plan.json"))
    raw_dense_y, raw_dense_times, dense_grid = load_val200_dense201(plan)

    # PDEBench 1D Burgers HDF5 stores dt=0.01 across t in [0, 2] (201 frames) with a 202-entry t-coordinate;
    # indices 0..100 span the exact continuous-time operator domain t in [0.00, 1.00].
    dense_y101 = raw_dense_y[:, :101, :]
    dense_t101 = raw_dense_times[:101]
    np.testing.assert_allclose(dense_t101, np.linspace(0.0, 1.0, 101), atol=1e-6)
    np.testing.assert_allclose(dense_grid, arrays["grid256"], atol=1e-7)
    np.testing.assert_allclose(dense_y101[:, 0], arrays["val_x"], atol=1e-6)
    np.testing.assert_allclose(dense_y101[:, [0, 10, 25, 50, 100]], arrays["val_y"], atol=1e-6)

    # Verify bit-identical pairing across all 12 warm and 15 continuation result receipts
    for seed in plan["seeds"]:
        w_sigs = set()
        for w_name in plan["warm_families"]:
            r = read(OUT / f"{w_name}_s{seed}/result.json")
            if file_hash(OUT / f"{w_name}_s{seed}/checkpoints/final.pt") != r["final_sha256"]:
                raise ValueError(f"Warm final checkpoint hash mismatch: {w_name}_s{seed}")
            w_sigs.add((r["initial"], r["batch_hash"], r["parameters_real"]))
        if len(w_sigs) != 1:
            raise ValueError(f"Warm pairing mismatch at seed {seed}")

        c_sigs = set()
        for arm_name in plan["arms"]:
            r = read(OUT / f"{arm_name}_s{seed}/result.json")
            if file_hash(OUT / f"{arm_name}_s{seed}/checkpoints/final.pt") != r["final_sha256"]:
                raise ValueError(f"Continuation final checkpoint hash mismatch: {arm_name}_s{seed}")
            c_sigs.add((r["batch_hash"], r["collocation_hash"]))
        if len(c_sigs) != 1:
            raise ValueError(f"Continuation pairing mismatch at seed {seed}")

    val_x = np.asarray(arrays["val_x"], dtype=np.float64)
    val_y5 = np.asarray(arrays["val_y"], dtype=np.float64)
    times5 = np.asarray(arrays["times"], dtype=np.float64)
    train_x = np.asarray(arrays["train_x"], dtype=np.float64)
    eval_cols = plan["evaluation_columns"]
    early_idx = list(range(1, 10))  # Unseen early shock-formation transient t in [0.01, 0.09]

    all_sources = {}
    for arm_name, arm_spec in plan["arms"].items():
        all_sources[arm_name] = dict(
            kind="generalized",
            ansatz_kind=arm_spec["ansatz_kind"],
            tau=arm_spec["tau"],
            cps=[OUT / f"{arm_name}_s{s}/checkpoints/final.pt" for s in plan["seeds"]],
        )
    all_sources["soft_data_only"] = dict(
        kind="historical_soft",
        cps=[ROOT / f"results/fno_regularization_v1/none_r0_s{s}/checkpoints/final.pt" for s in plan["seeds"]],
    )
    all_sources["soft_curvature_r1"] = dict(
        kind="historical_soft",
        cps=[ROOT / f"results/burgers_strength_extension_v1/curvature_r1_s{s}/checkpoints/final.pt" for s in plan["seeds"]],
    )
    all_sources["soft_physics_r3"] = dict(
        kind="historical_soft",
        cps=[ROOT / f"results/burgers_strength_extension_v1/physics_r3_s{s}/checkpoints/final.pt" for s in plan["seeds"]],
    )

    arm_summaries = {}
    case_primary = {}
    case_early9 = {}
    case_dense101 = {}

    for arm_name, spec in all_sources.items():
        seed_rows = []
        for cp in spec["cps"]:
            if spec["kind"] == "generalized":
                pred5 = predict_generalized_checkpoint(cp, spec["ansatz_kind"], spec["tau"], val_x, times5, dense_grid, device)
                pred101 = predict_generalized_checkpoint(cp, spec["ansatz_kind"], spec["tau"], val_x, dense_t101, dense_grid, device)
            else:
                pred5 = predict_historical_soft_checkpoint(cp, val_x, times5, dense_grid, device)
                pred101 = predict_historical_soft_checkpoint(cp, val_x, dense_t101, dense_grid, device)

            e5 = trajectory_errors(pred5, val_y5)
            e101 = trajectory_errors(pred101, dense_y101)
            be = band_errors(pred5, val_y5, train_x, length=1.0, columns=eval_cols)
            seed_rows.append(dict(
                primary_field=float(e5[:, eval_cols].mean()),
                per_case_primary=e5[:, eval_cols].mean(axis=1),
                initial_t0_field=float(e5[:, 0].mean()),
                by_time5=e5.mean(axis=0),
                early_transient_9_field=float(e101[:, early_idx].mean()),
                per_case_early9=e101[:, early_idx].mean(axis=1),
                dense_101_all_field=float(e101.mean()),
                per_case_dense101=e101.mean(axis=1),
                gradient_relative=float(be["gradient"]["relative_mean"]),
                curvature_relative=float(be["curvature"]["relative_mean"]),
                high_band_65_128_curvature_share=float(be["curvature"]["error_energy_shares"]["65_128"]),
            ))

        case_primary[arm_name] = np.mean([r["per_case_primary"] for r in seed_rows], axis=0)
        case_early9[arm_name] = np.mean([r["per_case_early9"] for r in seed_rows], axis=0)
        case_dense101[arm_name] = np.mean([r["per_case_dense101"] for r in seed_rows], axis=0)

        arm_summaries[arm_name] = dict(
            primary_field=float(np.mean([r["primary_field"] for r in seed_rows])),
            per_seed_primary=[float(r["primary_field"]) for r in seed_rows],
            initial_t0_field=float(np.mean([r["initial_t0_field"] for r in seed_rows])),
            early_transient_0p01_0p09_field=float(np.mean([r["early_transient_9_field"] for r in seed_rows])),
            dense_101_continuous_0_to_1_field=float(np.mean([r["dense_101_all_field"] for r in seed_rows])),
            by_time_5=[float(v) for v in np.mean([r["by_time5"] for r in seed_rows], axis=0)],
            gradient_relative=float(np.mean([r["gradient_relative"] for r in seed_rows])),
            curvature_relative=float(np.mean([r["curvature_relative"] for r in seed_rows])),
            high_band_65_128_curvature_share=float(np.mean([r["high_band_65_128_curvature_share"] for r in seed_rows])),
        )

    contrasts = {}
    for offset, (cname, left, right) in enumerate(plan["primary_contrasts"]):
        dp = case_primary[left] - case_primary[right]
        de = case_early9[left] - case_early9[right]
        dd = case_dense101[left] - case_dense101[right]
        contrasts[cname] = dict(
            left=left,
            right=right,
            primary_4time_difference=float(dp.mean()),
            primary_4time_relative_gain=float(-dp.mean() / case_primary[right].mean()),
            primary_4time_ci95=bootstrap_ci(dp, plan["bootstrap_seed"] + offset, plan["bootstrap_replicates"]),
            early_transient_0p01_0p09_difference=float(de.mean()),
            early_transient_0p01_0p09_ci95=bootstrap_ci(de, plan["bootstrap_seed"] + 100 + offset, plan["bootstrap_replicates"]),
            dense_101_0_to_1_difference=float(dd.mean()),
            dense_101_0_to_1_ci95=bootstrap_ci(dd, plan["bootstrap_seed"] + 200 + offset, plan["bootstrap_replicates"]),
        )

    summary = dict(
        plan_sha256=file_hash(plan_path),
        scope=plan["scope"],
        val_trajectories=len(val_x),
        dense_horizon="t in [0.00, 1.00], 101 snapshots (dt = 0.01); early transient = t in [0.01, 0.09] (9 unseen snapshots)",
        pairing_verified=True,
        arms=arm_summaries,
        contrasts=contrasts,
    )
    atomic_json(OUT / "summary.json", summary)
    print("JCP REINFORCEMENT 1 SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    score_frozen_study()
