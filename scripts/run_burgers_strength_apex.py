"""Stage A1: Extend Burgers development strength grid to rho in {10, 30} to locate the PDE apex."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from filelock import FileLock
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.fno_regularization_core import train_one
from scripts.run_incremental_modal import committed
from scripts.run_physics_token import load_data
from scripts.run_public_ridge_residual import digest, locked_json
from src.public_benchmark import atomic_json, file_hash
from src.utils import env_fingerprint

ORIGINAL = ROOT / "results/fno_regularization_v1"
EXT_V1 = ROOT / "results/burgers_strength_extension_v1"
OUT = ROOT / "results/burgers_strength_apex_v1"
DATA_PLAN = ROOT / "results/physics_token_v1/plan.json"
NEW_STRENGTHS = [10.0, 30.0]
FULL_GRID = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_best_strength(curve_by_rho):
    """Select strength with lowest three-seed mean, breaking ties toward smaller rho."""
    ordered = sorted((float(r), vals) for r, vals in curve_by_rho.items())
    best_rho, best_vals = min(ordered, key=lambda item: (float(np.mean(item[1])), item[0]))
    rhos = [r for r, _ in ordered]
    is_interior = rhos[0] < best_rho < rhos[-1]
    return dict(
        selected_rho=best_rho,
        mean=float(np.mean(best_vals)),
        per_seed=[float(x) for x in best_vals],
        is_interior_optimum=bool(is_interior),
    )


def make_plan():
    original = read(ORIGINAL / "plan.json")
    ext_v1 = read(EXT_V1 / "plan.json")
    for name, expected in original["source"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Original training implementation changed: {name}")
    baseline = read(ORIGINAL / "none_r0_s0/result.json")["identity"]
    data_plan = read(DATA_PLAN)
    train_ids, val_ids = data_plan["train_ids"], data_plan["val_ids"]
    if (len(set(train_ids)), len(set(val_ids))) != (100, 200) or set(train_ids) & set(val_ids):
        raise ValueError("Invalid original split")
    sources = dict(original["source"])
    for name in (
        "scripts/run_burgers_strength_apex.py",
        "docs/BURGERS_STRENGTH_APEX_V1.md",
        "scripts/run_physics_token.py",
        "scripts/physics_token_core.py",
        "src/resume.py",
    ):
        sources[name] = file_hash(ROOT / name)
    hist_orig = {p.parent.name: file_hash(p) for p in sorted(ORIGINAL.glob("*/result.json"))}
    hist_ext1 = {p.parent.name: file_hash(p) for p in sorted(EXT_V1.glob("*/result.json"))}
    if len(hist_orig) != 30 or len(hist_ext1) != 18:
        raise ValueError("Expected 30 original and 18 v1-extension runs")
    return dict(
        version="burgers_strength_apex_v1",
        original_plan_sha256=file_hash(ORIGINAL / "plan.json"),
        extension_v1_plan_sha256=file_hash(EXT_V1 / "plan.json"),
        original_results=hist_orig,
        extension_v1_results=hist_ext1,
        data=baseline["context"]["data"],
        environment=baseline["environment"],
        original_data_plan_sha256=file_hash(DATA_PLAN),
        train_ids=train_ids,
        val_ids=val_ids,
        warm_checkpoints=original["warm_checkpoints"],
        source=sources,
        kinds=original["kinds"],
        seeds=original["seeds"],
        prior_strengths=ext_v1["original_strengths"] + ext_v1["new_strengths"],
        new_strengths=NEW_STRENGTHS,
        full_grid=FULL_GRID,
        selection="Lowest three-seed mean on the same 200 development cases at step 750; tie to smaller strength.",
        inference="Development curve completion to test interior U-shaped optimum of PDE residual; untouched 171 holdout IDs remain unopened.",
    )


def summarize_seven_points(plan):
    none_scores = [
        read(ORIGINAL / f"none_r0_s{seed}/result.json")["metrics"]["val"]["primary"]
        for seed in plan["seeds"]
    ]
    none_cases = np.array([
        read(ORIGINAL / f"none_r0_s{seed}/result.json")["metrics"]["val"]["per_sample"]
        for seed in plan["seeds"]
    ])
    families = {}
    per_case_selected = {}
    for kind in plan["kinds"]:
        curve = {}
        case_table = {}
        for rho in FULL_GRID:
            if rho in (0.03, 0.1, 0.3):
                base = ORIGINAL
            elif rho in (1.0, 3.0):
                base = EXT_V1
            else:
                base = OUT
            vals = []
            cases = []
            for seed in plan["seeds"]:
                rec = read(base / f"{kind}_r{rho:g}_s{seed}/result.json")
                vals.append(float(rec["metrics"]["val"]["primary"]))
                cases.append(rec["metrics"]["val"]["per_sample"])
            key = f"{rho:g}"
            curve[key] = vals
            case_table[key] = np.array(cases)
        best = select_best_strength(curve)
        best_key = f"{best['selected_rho']:g}"
        families[kind] = dict(
            by_rho={k: dict(mean=float(np.mean(v)), per_seed=v) for k, v in curve.items()},
            selection=best,
        )
        per_case_selected[kind] = case_table[best_key]

    pde_sel = per_case_selected["physics"]
    curv_sel = per_case_selected["curvature"]
    diff_per_seed = (pde_sel - curv_sel).mean(axis=1)
    summary = dict(
        plan_sha256=file_hash(OUT / "plan.json"),
        data_only=dict(mean=float(np.mean(none_scores)), per_seed=[float(x) for x in none_scores]),
        families=families,
        selected_pde_minus_curvature=dict(
            pde_rho=families["physics"]["selection"]["selected_rho"],
            curvature_rho=families["curvature"]["selection"]["selected_rho"],
            mean_difference=float(diff_per_seed.mean()),
            per_seed_difference=[float(x) for x in diff_per_seed],
            pde_is_interior_optimum=families["physics"]["selection"]["is_interior_optimum"],
            curvature_is_interior_optimum=families["curvature"]["selection"]["is_interior_optimum"],
        ),
        data_only_case_mean_check=float(none_cases.mean()),
    )
    atomic_json(OUT / "seven_point_summary.json", summary)
    return summary


def run(plan):
    committed(OUT / "plan.json")
    device = torch.device("cuda")
    if env_fingerprint(device) != plan["environment"]:
        raise ValueError("Training environment differs from original")
    arrays, data = load_data(read(DATA_PLAN))
    if data != plan["data"]:
        raise ValueError("Development cache differs from the original")
    context = dict(plan=digest(plan), data=data)
    done = []
    for kind in plan["kinds"]:
        for strength in plan["new_strengths"]:
            for seed in plan["seeds"]:
                reference = read(ORIGINAL / f"{kind}_r0.3_s{seed}/result.json")
                warm = ROOT / f"results/time_fno_baseline_v1/s{seed}/checkpoints/latest.pt"
                if file_hash(warm) != plan["warm_checkpoints"][str(seed)]:
                    raise ValueError(f"Warm checkpoint changed for seed {seed}")
                config = dict(reference["identity"]["config"], strength=strength)
                arm = f"{kind}_r{strength:g}_s{seed}"
                result = train_one(config, arrays, context, warm, OUT / arm, device)
                for key in ("initial", "batch_hash", "collocation_hash", "parameters_real", "calibration"):
                    if result[key] != reference[key]:
                        raise ValueError(f"Historical pairing mismatch in {arm}: {key}")
                done.append(arm)
                atomic_json(OUT / "progress.json", dict(completed_runs=len(done), total_runs=18, runs=done))
    summary = summarize_seven_points(plan)
    atomic_json(OUT / "progress.json", dict(completed_runs=len(done), total_runs=18, runs=done, status="completed"))
    print("SEVEN-POINT SUMMARY:", json.dumps(summary["selected_pde_minus_curvature"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "run", "summary"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "training.lock"), timeout=0):
        plan = make_plan()
        locked_json(OUT / "plan.json", plan)
        if args.stage == "run":
            run(plan)
        elif args.stage == "summary":
            print(json.dumps(summarize_seven_points(plan), indent=2))
