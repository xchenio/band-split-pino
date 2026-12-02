"""Retrain one seed and one continuation objective. Use python -m scripts.train.

The full budget is 1,500 warm and 750 continuation updates. Evaluation is on the
development cohort; the historical confirmation metrics are archived separately.
"""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import torch

from scripts import allen_coupling, allen_pointwise_control_core, fno_regularization_core
from scripts import physics_stress_core, time_fno_baseline
from scripts.allen_cahn_data import initial
from scripts.allen_cahn_trajectory_v1 import trajectories
from scripts.allen_interval_replication_data import observations, split_ids, TIMES
from scripts.periodic_curvature_core import make_model
from scripts.stress_observations import observations as stress_observations
from scripts.training_utils import digest
from src.public_benchmark import file_hash
from src.utils import code_fingerprint

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "burgers": ("none", "physics", "gradient", "curvature"),
    "burgers-stress": ("none", "physics", "curvature"),
    "allen-pilot": ("none", "physics", "curvature"),
    "allen": ("none", "full", "interval_uniform", "pointwise_nodes"),
    "allen-coupling": ("none", "full", "low", "coupled", "decoupled"),
}


def burgers_fields(source):
    plan = json.loads((ROOT / "scripts/burgers_split.json").read_text())
    if not source.is_file() or file_hash(source) != plan["dataset_sha256"]:
        raise ValueError("Supply the registered PDEBench Burgers Nu0.001 HDF5 via --source.")
    with h5py.File(source, "r") as h:
        if h["tensor"].shape != (10000, 201, 1024):
            raise ValueError("Unexpected upstream array dimensions")
        np.testing.assert_allclose(h["t-coordinate"][plan["time_indices"]], plan["times"], atol=1e-7)
        data = dict(times=plan["times"], grid256=h["x-coordinate"][::4])
        for split in ("train", "val"):
            ids = plan[split + "_ids"]
            y = np.stack([h["tensor"][i, plan["time_indices"], ::4] for i in ids])
            data.update({split + "_x": y[:, 0].copy(), split + "_y": y, split + "_ids": ids})
    return data, plan["dataset_sha256"]


def allen_fields(historical_split):
    split = split_ids() if not historical_split else {
        "train_ids": list(range(200000, 200100)), "val_ids": list(range(200100, 200300))
    }
    archive = ROOT / "data/allen_cahn_development.npz"
    if archive.is_file():
        with np.load(archive, allow_pickle=False) as a:
            ids, x, y = a["ids"].copy(), a["x"].copy(), a["y"].copy()
            np.testing.assert_array_equal(a["times"], TIMES)
    else:
        ids = np.arange(200000, 200300)
        x = initial(ids)
        y = trajectories(x, TIMES)
    if (x.shape != (300, 256) or y.shape != (300, 5, 256)
            or not np.array_equal(ids, np.arange(200000, 200300))
            or not np.array_equal(x, y[:, 0])):
        raise ValueError("Invalid Allen-Cahn development cohort")
    data = dict(times=TIMES, grid256=np.arange(256) * 2 / 256, **split)
    for s in ("train", "val"):
        ix = np.asarray(split[s + "_ids"]) - 200000
        data[s + "_x"], data[s + "_y"] = x[ix], y[ix]
    return data, "split-step Fourier solver / 200000-200299"


def coupling_subset(full, group):
    permuted = np.random.default_rng(20261201).permutation(full["val_ids"])
    ids = sorted((permuted[:100] if group == "tuning" else permuted[100:]).tolist())
    indices = [full["val_ids"].index(i) for i in ids]
    return dict(full, val_x=full["val_x"][indices], val_y=full["val_y"][indices], val_ids=ids)


def run(args):
    is_burgers = args.study.startswith("burgers")
    periodic = args.study in ("allen", "allen-coupling")
    raw, source = burgers_fields(args.source) if is_burgers else allen_fields(not periodic)
    context = dict(study=args.study, condition=args.condition, source=source,
                   source_fingerprint=code_fingerprint(ROOT),
                   split=digest([raw["train_ids"], raw["val_ids"]]))
    common = dict(seed=args.seed, width=16, modes=16, layers=4, batch_size=16, weight_decay=.0001,
                  eval_every=250, checkpoint_every=50, resolved_max_mode=16, lr_min=.00001,
                  diffusion=.001 / np.pi if is_burgers else .01)
    a = raw
    if args.study != "burgers":
        prepare = observations if periodic else stress_observations
        a, obs = prepare(raw, args.condition)
        context["observations"] = obs["observation_sha256"]
        common.update(pde="burgers" if is_burgers else "allen_cahn", reaction=0. if is_burgers else 5.,
                      length=1. if is_burgers else 2., time_lower=.1 if is_burgers else .05,
                      time_upper=1. if is_burgers else .5,
                      evaluation_columns=[1, 2, 3] if "sparse" in args.condition else [1, 2, 3, 4])
    if periodic:
        common.update(position="periodic", position_center=float(a["grid256"].mean()),
                      position_scale=float(a["grid256"].std() * np.sqrt(2)),
                      interval_nodes=5, interval_half_widths=[.005, .01])

    folder = args.out / args.study / args.condition / f"s{args.seed}" / f"warm{args.warm_steps}"
    warm = dict(common, steps=args.warm_steps, lr=.001)
    model_device = torch.device(args.device)
    if args.study == "burgers":
        time_fno_baseline.train_one(warm, a, context, folder / "warm", model_device)
    else:
        warm.update(kind="warm", strength=0.)
        trainer = allen_pointwise_control_core if periodic else physics_stress_core
        trainer.train_one(warm, a, context, folder / "warm", model_device)
    checkpoint = folder / "warm/checkpoints/latest.pt"

    strength = 0. if args.arm == "none" else args.strength
    c = dict(common, steps=args.steps, lr=.0003, kind=args.arm, strength=strength)
    output = folder / f"steps{args.steps}_{args.arm}_r{strength:g}"
    if args.study == "burgers":
        return fno_regularization_core.train_one(c, a, context, checkpoint, output, model_device)
    if args.study == "allen-coupling":
        a = coupling_subset(a, args.group)
        c["evaluation_columns"] = [1, 2, 3]
        context = dict(context, assessment_group=args.group, val_ids=a["val_ids"])
        with ExitStack() as stack:
            stack.enter_context(patch.object(physics_stress_core, "TimeFNO1d",
                                             lambda w, m, l: make_model(c, w, m, l)))
            stack.enter_context(patch.object(physics_stress_core, "penalties", allen_coupling.penalties))
            return physics_stress_core.train_one(c, a, context, output / args.group, model_device, checkpoint)
    return trainer.train_one(c, a, context, output, model_device, checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=ARMS)
    parser.add_argument("--arm", required=True, help="Burgers: none/physics/gradient/curvature. "
                        "Allen: none/full/interval_uniform/pointwise_nodes. "
                        "Coupling: none/full/low/coupled/decoupled.")
    parser.add_argument("--condition", choices=("dense", "sparse", "noisy_dense", "noisy_sparse"),
                        default="dense")
    parser.add_argument("--group", choices=("tuning", "assessment"), default="assessment",
                        help="Development half for the coupling experiment.")
    parser.add_argument("--strength", type=float, default=.3, help="Initial penalty-to-data gradient ratio.")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--source", type=Path, default=ROOT / "external_data/pdebench/1D_Burgers_Sols_Nu0.001.hdf5")
    parser.add_argument("--out", type=Path, default=ROOT / "retraining")
    parser.add_argument("--warm-steps", type=int, default=1500)
    parser.add_argument("--steps", type=int, default=750)
    args = parser.parse_args()
    allowed = {"burgers": ("dense",), "allen-pilot": ("dense",),
               "burgers-stress": ("sparse", "noisy_dense", "noisy_sparse")}
    if args.condition not in allowed.get(args.study, ("dense","sparse")):
        parser.error("Condition is outside this experiment's protocol")
    if args.arm not in ARMS[args.study]:
        parser.error(f"Available arms for {args.study}: {', '.join(ARMS[args.study])}")
    if min(args.steps, args.warm_steps) < 1 or args.strength < 0 or not np.isfinite(args.strength):
        parser.error("Budgets must be positive and strength finite and nonnegative")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    record = run(args)
    print("Development mean relative field error", record["metrics"]["val"]["primary"])


if __name__ == "__main__":
    main()
