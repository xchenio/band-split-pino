"""Stage A2: Unconditional multi-split and multi-seed Burgers replication (8 independent splits x 3 forked arms)."""
import argparse
import itertools
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from filelock import FileLock
import numpy as np
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.fno_regularization_core import train_one as train_continuation
from scripts.run_incremental_modal import committed
from scripts.run_physics_token import load_data
from scripts.run_public_ridge_residual import digest, locked_json
from scripts.time_fno_baseline import train_one as train_warm
from src.public_benchmark import atomic_json, file_hash
from src.utils import env_fingerprint

OUT = ROOT / "results/burgers_multiseed_unconditional_v1"
DATA_PLAN = ROOT / "results/physics_token_v1/plan.json"
ORIGINAL_REG = ROOT / "results/fno_regularization_v1/plan.json"
N_REPLICATES = 8
ARMS = [
    ("none", "none", 0.0),
    ("physics_r3", "physics", 3.0),
    ("curvature_r1", "curvature", 1.0),
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def exact_sign_flip_pvalue(deltas):
    """Exact two-sided paired sign-flip permutation p-value across independent replicates."""
    d = np.asarray(deltas, dtype=float)
    n = len(d)
    observed = abs(float(d.mean()))
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    flipped_means = np.abs((signs * d[None, :]).mean(axis=1))
    return float(np.mean(flipped_means >= observed - 1e-15))


def hierarchical_bootstrap_ci(case_diff_matrix, seed=2026120799, replicates=10000, alpha=0.05):
    """Two-level bootstrap: resample training replicates, then evaluation trajectories within each replicate."""
    mat = np.asarray(case_diff_matrix, dtype=float)
    n_rep, n_cases = mat.shape
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=float)
    for i in range(replicates):
        rep_idx = rng.integers(0, n_rep, size=n_rep)
        case_idx = rng.integers(0, n_cases, size=(n_rep, n_cases))
        draws[i] = mat[rep_idx[:, None], case_idx].mean()
    lo, hi = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0])
    return [float(lo), float(hi)]


def unconditional_contrast_stats(mat_a, mat_b, seed=2026120799):
    """Compute unconditional statistics across R independent split/init replicates (shape R x M)."""
    diff_mat = np.asarray(mat_a, dtype=float) - np.asarray(mat_b, dtype=float)
    rep_deltas = diff_mat.mean(axis=1)
    n_rep = len(rep_deltas)
    mean_diff = float(rep_deltas.mean())
    sd_diff = float(rep_deltas.std(ddof=1))
    se_diff = sd_diff / math.sqrt(n_rep)
    t_crit = float(stats.t.ppf(0.975, df=n_rep - 1))
    t_ci = [mean_diff - t_crit * se_diff, mean_diff + t_crit * se_diff]
    hier_ci = hierarchical_bootstrap_ci(diff_mat, seed=seed)
    pval = exact_sign_flip_pvalue(rep_deltas)
    mean_b = float(np.mean(mat_b))
    return dict(
        mean_difference=mean_diff,
        relative_difference_vs_comparator=float(mean_diff / mean_b),
        replicate_sd=sd_diff,
        per_replicate_difference=[float(x) for x in rep_deltas],
        favorable_left_count=int(np.sum(rep_deltas < 0.0)),
        total_replicates=n_rep,
        paired_t_ci95=t_ci,
        hierarchical_bootstrap_ci95=hier_ci,
        exact_sign_flip_pvalue=pval,
    )


def build_pool(arrays, data_plan):
    pool_ids = list(data_plan["train_ids"]) + list(data_plan["val_ids"])
    pool_x = np.concatenate([arrays["train_x"], arrays["val_x"]], axis=0)
    pool_y = np.concatenate([arrays["train_y"], arrays["val_y"]], axis=0)
    if len(set(pool_ids)) != 300 or pool_x.shape[0] != 300 or pool_y.shape[0] != 300:
        raise ValueError("Expected 300 distinct trajectories in development pool")
    return pool_ids, pool_x, pool_y


def make_plan():
    orig_reg = read(ORIGINAL_REG)
    for name, expected in orig_reg["source"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Sealed core dependency changed: {name}")
    data_plan = read(DATA_PLAN)
    pool_ids = list(data_plan["train_ids"]) + list(data_plan["val_ids"])
    if len(set(pool_ids)) != 300:
        raise ValueError("Expected 300 distinct pool IDs")
    splits = []
    for rep in range(N_REPLICATES):
        rng = np.random.default_rng(2026120700 + rep)
        perm = rng.permutation(300).tolist()
        tr_idx = sorted(perm[:100])
        va_idx = sorted(perm[100:])
        splits.append(dict(
            replicate=rep,
            model_seed=100 + rep,
            split_rng_seed=2026120700 + rep,
            train_pool_indices=tr_idx,
            val_pool_indices=va_idx,
            train_ids=[pool_ids[i] for i in tr_idx],
            val_ids=[pool_ids[i] for i in va_idx],
        ))
    sources = dict(orig_reg["source"])
    for name in (
        "scripts/run_burgers_multiseed_unconditional.py",
        "docs/BURGERS_MULTISEED_UNCONDITIONAL_V1.md",
        "scripts/time_fno_baseline.py",
        "scripts/run_physics_token.py",
        "src/resume.py",
    ):
        sources[name] = file_hash(ROOT / name)
    return dict(
        version="burgers_multiseed_unconditional_v1",
        parent_data_plan_sha256=file_hash(DATA_PLAN),
        apex_summary_sha256=file_hash(ROOT / "results/burgers_strength_apex_v1/seven_point_summary.json"),
        source=sources,
        pool_ids=pool_ids,
        n_replicates=N_REPLICATES,
        warm_steps=1500,
        continuation_steps=750,
        width=16,
        modes=16,
        layers=4,
        batch_size=16,
        weight_decay=1e-4,
        warm_lr=1e-3,
        cont_lr=3e-4,
        lr_min=1e-5,
        eval_every=250,
        checkpoint_every=50,
        diffusion=0.001 / float(np.pi),
        resolved_max_mode=16,
        arms=[dict(label=a, kind=k, strength=s) for a, k, s in ARMS],
        replicates=splits,
        bootstrap_seed=2026120799,
        inference="Unconditional across 8 independent 100/200 data splits and fresh model/optimizer initializations within the 300-trajectory development pool. Zero new holdout IDs opened.",
    )


def summarize(plan):
    scores_by_arm = {label: [] for label, _, _ in ARMS}
    means_by_arm = {label: [] for label, _, _ in ARMS}
    for rep_info in plan["replicates"]:
        rep = rep_info["replicate"]
        for label, _, _ in ARMS:
            rec = read(OUT / f"rep{rep}/{label}/result.json")
            scores_by_arm[label].append(rec["metrics"]["val"]["per_sample"])
            means_by_arm[label].append(float(rec["metrics"]["val"]["primary"]))
    mats = {k: np.array(v, dtype=float) for k, v in scores_by_arm.items()}
    summary = dict(
        plan_sha256=file_hash(OUT / "plan.json"),
        n_replicates=plan["n_replicates"],
        arms={
            label: dict(
                mean=float(np.mean(means_by_arm[label])),
                replicate_sd=float(np.std(means_by_arm[label], ddof=1)),
                per_replicate=[float(x) for x in means_by_arm[label]],
            )
            for label, _, _ in ARMS
        },
        contrasts=dict(
            physics_r3_minus_none=unconditional_contrast_stats(mats["physics_r3"], mats["none"], seed=plan["bootstrap_seed"]),
            curvature_r1_minus_none=unconditional_contrast_stats(mats["curvature_r1"], mats["none"], seed=plan["bootstrap_seed"] + 1),
            physics_r3_minus_curvature_r1=unconditional_contrast_stats(mats["physics_r3"], mats["curvature_r1"], seed=plan["bootstrap_seed"] + 2),
        ),
    )
    atomic_json(OUT / "summary.json", summary)
    return summary


def run(plan):
    committed(OUT / "plan.json")
    for name, expected in plan["source"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Sealed source changed: {name}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arrays_orig, data_meta = load_data(read(DATA_PLAN))
    _, pool_x, pool_y = build_pool(arrays_orig, read(DATA_PLAN))
    plan_digest = digest(plan)
    total_jobs = plan["n_replicates"] * (1 + len(ARMS))
    completed = 0

    for rep_info in plan["replicates"]:
        rep = rep_info["replicate"]
        mseed = rep_info["model_seed"]
        tr_idx = rep_info["train_pool_indices"]
        va_idx = rep_info["val_pool_indices"]
        rep_arrays = dict(
            times=arrays_orig["times"],
            grid256=arrays_orig["grid256"],
            train_x=pool_x[tr_idx],
            train_y=pool_y[tr_idx],
            val_x=pool_x[va_idx],
            val_y=pool_y[va_idx],
        )
        rep_context = dict(
            plan=plan_digest,
            parent_data=data_meta,
            replicate=rep,
            split_digest=digest([rep_info["train_ids"], rep_info["val_ids"]]),
        )
        warm_cfg = dict(
            seed=mseed,
            steps=plan["warm_steps"],
            width=plan["width"],
            modes=plan["modes"],
            layers=plan["layers"],
            lr=plan["warm_lr"],
            lr_min=plan["lr_min"],
            weight_decay=plan["weight_decay"],
            batch_size=plan["batch_size"],
            eval_every=plan["eval_every"],
            checkpoint_every=plan["checkpoint_every"],
            diffusion=plan["diffusion"],
            resolved_max_mode=plan["resolved_max_mode"],
        )
        warm_dir = OUT / f"rep{rep}/warm"
        train_warm(warm_cfg, rep_arrays, rep_context, warm_dir, device)
        warm_cp = warm_dir / "checkpoints/latest.pt"
        completed += 1
        atomic_json(OUT / "progress.json", dict(completed_jobs=completed, total_jobs=total_jobs, current=f"rep{rep}/warm"))

        pair_ref = None
        for label, kind, strength in ARMS:
            cont_cfg = dict(
                seed=mseed,
                kind=kind,
                strength=strength,
                steps=plan["continuation_steps"],
                width=plan["width"],
                modes=plan["modes"],
                layers=plan["layers"],
                lr=plan["cont_lr"],
                lr_min=plan["lr_min"],
                weight_decay=plan["weight_decay"],
                batch_size=plan["batch_size"],
                eval_every=plan["eval_every"],
                checkpoint_every=plan["checkpoint_every"],
                diffusion=plan["diffusion"],
                resolved_max_mode=plan["resolved_max_mode"],
            )
            arm_dir = OUT / f"rep{rep}/{label}"
            res = train_continuation(cont_cfg, rep_arrays, rep_context, warm_cp, arm_dir, device)
            sig = (res["initial"], res["batch_hash"], res["collocation_hash"], res["parameters_real"], res["calibration"])
            if pair_ref is None:
                pair_ref = sig
            elif sig != pair_ref:
                raise ValueError(f"Fork pairing mismatch within replicate {rep} arm {label}")
            completed += 1
            atomic_json(OUT / "progress.json", dict(completed_jobs=completed, total_jobs=total_jobs, current=f"rep{rep}/{label}"))

    summary = summarize(plan)
    atomic_json(OUT / "progress.json", dict(completed_jobs=completed, total_jobs=total_jobs, status="completed"))
    print("UNCONDITIONAL SUMMARY:", json.dumps(summary["contrasts"], indent=2), flush=True)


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
            print(json.dumps(summarize(plan), indent=2))
