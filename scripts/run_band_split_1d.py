"""Stage C runner: Band-Split Dynamic PINO on 1D endpoint-supervised Allen-Cahn and 171 untouched Burgers trajectories."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from filelock import FileLock
import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.allen_energy_diagnostic_v1 import checked_energy
from scripts.allen_interval_replication_data import load_cached_split, observations
from scripts.field_derivative_diagnostics import band_errors
from scripts.objective_modal_core import sample_weights
from scripts.physics_token_core import trajectory_errors
from scripts.run_incremental_modal import committed
from scripts.run_physics_token import load_data as load_burgers_dev
from scripts.run_public_pod_readout import learning_rate
from scripts.run_public_ridge_residual import digest, event, git_commit, locked_json
from scripts.time_fno_baseline import predict as soft_predict
from src.band_split_fno import (
    band_split_terms,
    ema_multiplier_update,
    hard_ic_predict_grid,
    make_backbone,
)
from src.public_benchmark import atomic_json, file_hash
from src.resume import atomic_save, random_state, restore_random
from src.time_fno import TimeFNO1d
from src.utils import env_fingerprint, set_seed

OUT = ROOT / "results/band_split_pino_1d_v1"
CACHE = ROOT / "external_data/band_split_pino_1d_v1"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def grad_norm(loss: torch.Tensor, model: torch.nn.Module) -> float:
    grads = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True, allow_unused=True)
    sq = sum(g.abs().square().sum() for g in grads if g is not None)
    return float(torch.sqrt(sq).detach())


def train_hard_ic_warm(c: dict, arrays: dict, context: dict, folder: Path, device: torch.device):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(config=c, context=context, environment=env_fingerprint(device))
    manifest = folder / "manifest.json"
    if manifest.exists() and read(manifest)["identity"] != identity:
        raise ValueError("warm identity mismatch")
    if (folder / "result.json").exists():
        res = read(folder / "result.json")
        if res["identity"] != identity or file_hash(folder / "checkpoints/final.pt") != res["final_sha256"]:
            raise ValueError("warm result mismatch")
        print("[skip]", folder, flush=True)
        return res

    raw_tr = np.asarray(arrays["train_x"], dtype=float)
    truth_tr = np.asarray(arrays["train_y"], dtype=float)
    preselected = "val_times" in arrays
    obs_cols = list(range(truth_tr.shape[1])) if preselected else c["observed_columns"]
    obs_truth = truth_tr if preselected else truth_tr[:, obs_cols]
    norm = dict(mean=float(raw_tr.mean()), std=float(raw_tr.std()))
    scale = float(obs_truth.std())
    n = raw_tr.shape[-1]

    x_norm = {
        s: torch.tensor((np.asarray(arrays[s + "_x"], dtype=float) - norm["mean"]) / norm["std"],
                        dtype=torch.float32, device=device)
        for s in ("train", "val")
    }
    x_phys = {
        s: torch.tensor(np.asarray(arrays[s + "_x"], dtype=float), dtype=torch.float32, device=device)
        for s in ("train", "val")
    }
    obs_times_np = np.asarray(arrays["times"], dtype=float) if preselected else np.asarray(arrays["times"], dtype=float)[obs_cols]
    val_times_np = np.asarray(arrays.get("val_times", arrays["times"]), dtype=float)
    obs_times = torch.tensor(obs_times_np, dtype=torch.float32, device=device)
    val_times = torch.tensor(val_times_np, dtype=torch.float32, device=device)
    coords = torch.tensor(np.asarray(arrays["grid256"], dtype=float), dtype=torch.float32, device=device)

    obs_target = torch.tensor(obs_truth, dtype=torch.float32, device=device)
    w_flat, _ = sample_weights(obs_truth.reshape(-1, n), "normalized")
    weights = torch.tensor(w_flat.reshape(len(raw_tr), len(obs_times_np), 1), dtype=torch.float32, device=device)

    set_seed(c["seed"] + 5000)
    model = make_backbone(c).to(device)
    initial = hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    rng = np.random.default_rng(c["seed"] + 6000)

    step, seconds, history = 0, 0.0, []
    bh = hashlib.sha256(b"").hexdigest()
    cp_path = folder / "checkpoints/latest.pt"
    if cp_path.exists():
        cp = torch.load(cp_path, map_location="cpu", weights_only=False)
        if cp["identity"] != identity:
            raise ValueError("warm checkpoint mismatch")
        model.load_state_dict(cp["model"])
        optimizer.load_state_dict(cp["optimizer"])
        restore_random(cp["rng"], rng)
        step, seconds, history, bh = cp["step"], cp["seconds"], cp["history"], cp["batch_hash"]

    atomic_json(manifest, dict(identity=identity, status="running", git_commit=git_commit()))
    tau = float(c["tau"])
    eval_cols = c["evaluation_columns"]

    def evaluate():
        model.eval()
        scores = {}
        with torch.no_grad():
            for split in ("train", "val"):
                t_eval = obs_times if (split == "train" and preselected) else val_times
                cols_eval = list(range(len(obs_times_np))) if (split == "train" and preselected) else eval_cols
                preds = []
                for bn, bp in zip(x_norm[split].split(16), x_phys[split].split(16)):
                    preds.append(hard_ic_predict_grid(model, bn, bp, t_eval, coords, scale, tau))
                pred_np = torch.cat(preds, dim=0).cpu().numpy().astype(float)
                e = trajectory_errors(pred_np, arrays[split + "_y"])
                scores[split] = dict(
                    primary=float(e[:, cols_eval].mean()),
                    initial=float(e[:, 0].mean()),
                    by_time=e.mean(0).tolist(),
                )
        model.train()
        return dict(step=step, metrics=scores)

    def save():
        atomic_save(
            dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                 rng=random_state(rng), initial=initial, step=step, seconds=seconds,
                 history=history, batch_hash=bh, normalization=norm, scale=scale),
            cp_path,
        )
        atomic_json(folder / "progress.json", dict(step=step, total=c["steps"], status="running", last=history[-1]))

    if not history:
        history.append(evaluate())
        save()

    while step < c["steps"]:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        idx = rng.choice(len(raw_tr), min(c["batch_size"], len(raw_tr)), replace=False)
        bh = hashlib.sha256(bytes.fromhex(bh) + idx.astype("<i8").tobytes()).hexdigest()
        optimizer.param_groups[0]["lr"] = learning_rate(c, step)
        optimizer.zero_grad(set_to_none=True)
        pred_obs = hard_ic_predict_grid(model, x_norm["train"][idx], x_phys["train"][idx], obs_times, coords, scale, tau)
        loss = (weights[idx] * ((pred_obs - obs_target[idx]) / scale).square()).mean()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite warm loss")
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds += time.perf_counter() - t0
        step += 1
        if step % c["eval_every"] == 0 or step == c["steps"]:
            history.append(evaluate())
            event(folder, "evaluation", **history[-1])
            print(folder.name, "warm", step, history[-1]["metrics"]["val"]["primary"], flush=True)
        if step % c["checkpoint_every"] == 0 or step == c["steps"]:
            save()

    final = folder / "checkpoints/final.pt"
    atomic_save(
        dict(identity=identity, model=model.state_dict(), normalization=norm, scale=scale,
             step=step, initial=initial, batch_hash=bh),
        final,
    )
    res = dict(
        identity=identity, history=history, metrics=history[-1]["metrics"], seconds=seconds,
        initial=initial, batch_hash=bh,
        parameters_real=sum(v.numel() * (2 if v.is_complex() else 1) for v in model.parameters()),
        final_sha256=file_hash(final), git_commit=git_commit(),
    )
    atomic_json(folder / "result.json", res)
    atomic_json(manifest, dict(identity=identity, status="completed"))
    return res


def train_hard_ic_continuation(c: dict, arrays: dict, context: dict, warm_path: Path, folder: Path, device: torch.device):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(config=c, context=context, warm_sha256=file_hash(warm_path), environment=env_fingerprint(device))
    manifest = folder / "manifest.json"
    if manifest.exists() and read(manifest)["identity"] != identity:
        raise ValueError("continuation identity mismatch")
    if (folder / "result.json").exists():
        res = read(folder / "result.json")
        if res["identity"] != identity or file_hash(folder / "checkpoints/final.pt") != res["final_sha256"]:
            raise ValueError("continuation result mismatch")
        print("[skip]", folder.name, flush=True)
        return res

    warm = torch.load(warm_path, map_location="cpu", weights_only=False)
    norm, scale = warm["normalization"], float(warm["scale"])
    raw_tr = np.asarray(arrays["train_x"], dtype=float)
    truth_tr = np.asarray(arrays["train_y"], dtype=float)
    preselected = "val_times" in arrays
    obs_cols = list(range(truth_tr.shape[1])) if preselected else c["observed_columns"]
    obs_truth = truth_tr if preselected else truth_tr[:, obs_cols]
    n = raw_tr.shape[-1]

    x_norm = {
        s: torch.tensor((np.asarray(arrays[s + "_x"], dtype=float) - norm["mean"]) / norm["std"],
                        dtype=torch.float32, device=device)
        for s in ("train", "val")
    }
    x_phys = {
        s: torch.tensor(np.asarray(arrays[s + "_x"], dtype=float), dtype=torch.float32, device=device)
        for s in ("train", "val")
    }
    obs_times_np = np.asarray(arrays["times"], dtype=float) if preselected else np.asarray(arrays["times"], dtype=float)[obs_cols]
    val_times_np = np.asarray(arrays.get("val_times", arrays["times"]), dtype=float)
    obs_times = torch.tensor(obs_times_np, dtype=torch.float32, device=device)
    val_times = torch.tensor(val_times_np, dtype=torch.float32, device=device)
    coords = torch.tensor(np.asarray(arrays["grid256"], dtype=float), dtype=torch.float32, device=device)
    obs_target = torch.tensor(obs_truth, dtype=torch.float32, device=device)
    w_flat, _ = sample_weights(obs_truth.reshape(-1, n), "normalized")
    weights = torch.tensor(w_flat.reshape(len(raw_tr), len(obs_times_np), 1), dtype=torch.float32, device=device)

    set_seed(c["seed"] + 5000)
    model = make_backbone(c).to(device)
    model.load_state_dict(warm["model"])
    initial = hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    optimizer.load_state_dict(warm["optimizer"])
    rng = np.random.default_rng()
    restore_random(warm["rng"], rng)
    crng = np.random.default_rng(c["seed"] + 7000)

    tau = float(c["tau"])
    probe = np.arange(min(16, len(raw_tr)))
    pt = torch.linspace(float(c["time_lower"]), float(c["time_upper"]), len(probe), device=device)
    pred_probe = hard_ic_predict_grid(model, x_norm["train"][probe], x_phys["train"][probe], obs_times, coords, scale, tau)
    data_probe = (weights[probe] * ((pred_probe - obs_target[probe]) / scale).square()).mean()
    terms_probe = band_split_terms(model, x_norm["train"][probe], x_phys["train"][probe], pt, coords, scale, c)
    g_data = grad_norm(data_probe, model)
    p_norms = {k: grad_norm(v, model) for k, v in terms_probe.items()}
    unit_weights = {k: g_data / max(v, 1e-12) for k, v in p_norms.items()}
    calibration = dict(data_gradient_norm=g_data, penalty_gradient_norms=p_norms, unit_weights=unit_weights)
    del data_probe, terms_probe, pred_probe

    active_terms = c["active_terms"]  # dict mapping term_name -> target_rho
    mults = {k: float(rho) * unit_weights[k] for k, rho in active_terms.items() if rho > 0.0}

    step, seconds, history = 0, 0.0, []
    bh = warm["batch_hash"]
    ch = hashlib.sha256(b"").hexdigest()
    cp_path = folder / "checkpoints/latest.pt"
    if cp_path.exists():
        cp = torch.load(cp_path, map_location="cpu", weights_only=False)
        if cp["identity"] != identity:
            raise ValueError("continuation checkpoint mismatch")
        model.load_state_dict(cp["model"])
        optimizer.load_state_dict(cp["optimizer"])
        restore_random(cp["rng"], rng)
        crng.bit_generator.state = cp["collocation_rng"]
        step, seconds, history, bh, ch, mults = (
            cp["step"], cp["seconds"], cp["history"], cp["batch_hash"], cp["collocation_hash"], cp["mults"]
        )

    atomic_json(manifest, dict(identity=identity, status="running", git_commit=git_commit()))
    eval_cols = c["evaluation_columns"]

    def evaluate():
        model.eval()
        scores = {}
        with torch.no_grad():
            for split in ("train", "val"):
                t_eval = obs_times if (split == "train" and preselected) else val_times
                cols_eval = list(range(len(obs_times_np))) if (split == "train" and preselected) else eval_cols
                preds = []
                for bn, bp in zip(x_norm[split].split(16), x_phys[split].split(16)):
                    preds.append(hard_ic_predict_grid(model, bn, bp, t_eval, coords, scale, tau))
                pred_np = torch.cat(preds, dim=0).cpu().numpy().astype(float)
                e = trajectory_errors(pred_np, arrays[split + "_y"])
                scores[split] = dict(
                    primary=float(e[:, cols_eval].mean()),
                    initial=float(e[:, 0].mean()),
                    by_time=e.mean(0).tolist(),
                )
        model.train()
        return dict(step=step, metrics=scores, current_multipliers=dict(mults))

    def save():
        atomic_save(
            dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                 rng=random_state(rng), collocation_rng=crng.bit_generator.state, initial=initial,
                 step=step, seconds=seconds, history=history, batch_hash=bh, collocation_hash=ch,
                 normalization=norm, scale=scale, calibration=calibration, mults=mults),
            cp_path,
        )
        atomic_json(folder / "progress.json", dict(step=step, total=c["steps"], status="running", last=history[-1]))

    if not history:
        history.append(evaluate())
        save()

    ema_every = int(c.get("ema_every", 0))
    while step < c["steps"]:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        idx = rng.choice(len(raw_tr), min(c["batch_size"], len(raw_tr)), replace=False)
        qt = crng.uniform(float(c["time_lower"]), float(c["time_upper"]), len(idx)).astype("<f4")
        bh = hashlib.sha256(bytes.fromhex(bh) + idx.astype("<i8").tobytes()).hexdigest()
        ch = hashlib.sha256(bytes.fromhex(ch) + qt.tobytes()).hexdigest()

        optimizer.param_groups[0]["lr"] = learning_rate(c, step)
        optimizer.zero_grad(set_to_none=True)
        pred_obs = hard_ic_predict_grid(model, x_norm["train"][idx], x_phys["train"][idx], obs_times, coords, scale, tau)
        dl = (weights[idx] * ((pred_obs - obs_target[idx]) / scale).square()).mean()
        terms = band_split_terms(model, x_norm["train"][idx], x_phys["train"][idx], torch.tensor(qt, device=device), coords, scale, c)

        if ema_every > 0 and step > 0 and (step % ema_every == 0) and mults:
            gd_now = grad_norm(dl, model)
            for k in list(mults.keys()):
                gp_now = grad_norm(terms[k], model)
                mults[k] = ema_multiplier_update(
                    mults[k], gd_now, gp_now, float(active_terms[k]), unit_weights[k], ema_decay=0.8
                )

        loss = dl + sum(mults[k] * terms[k] for k in mults)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite continuation loss")
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds += time.perf_counter() - t0
        step += 1
        if step % c["eval_every"] == 0 or step == c["steps"]:
            history.append(evaluate())
            event(folder, "evaluation", **history[-1])
            print(folder.name, step, history[-1]["metrics"]["val"]["primary"], flush=True)
        if step % c["checkpoint_every"] == 0 or step == c["steps"]:
            save()

    final = folder / "checkpoints/final.pt"
    atomic_save(
        dict(identity=identity, model=model.state_dict(), normalization=norm, scale=scale,
             step=step, initial=initial, batch_hash=bh, collocation_hash=ch, mults=mults),
        final,
    )
    res = dict(
        identity=identity, history=history, metrics=history[-1]["metrics"], seconds=seconds,
        initial=initial, batch_hash=bh, collocation_hash=ch, calibration=calibration,
        final_multipliers=mults,
        parameters_real=sum(v.numel() * (2 if v.is_complex() else 1) for v in model.parameters()),
        final_sha256=file_hash(final), git_commit=git_commit(),
    )
    atomic_json(folder / "result.json", res)
    atomic_json(manifest, dict(identity=identity, status="completed"))
    return res


def untouched_burgers_171_ids() -> list[int]:
    reg = read(ROOT / "results/burgers_strength_confirmation_v2/registry.json")
    conf_v2 = read(ROOT / "results/burgers_strength_confirmation_v2/plan.json")
    excluded = set(reg["excluded_ids"]) | set(conf_v2["confirmation_ids"])
    remaining = sorted(set(range(10000)) - excluded)
    if len(remaining) != 171:
        raise ValueError(f"Expected exactly 171 untouched Burgers IDs, got {len(remaining)}")
    return remaining


def load_burgers_171_fields(ids: list[int], plan: dict):
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE / "burgers_blind_171.pt"
    if cache_file.exists():
        obj = torch.load(cache_file, map_location="cpu", weights_only=False)
        if obj["ids"] == ids and obj["sha256"] == hashlib.sha256(obj["values"].tobytes()).hexdigest():
            return obj["values"], obj["grid"]
    src_path = ROOT / plan["burgers_source_file"]
    if file_hash(src_path) != plan["burgers_dataset_sha256"]:
        raise ValueError("Burgers HDF5 checksum mismatch")
    with h5py.File(src_path, "r") as f:
        grid = f["x-coordinate"][::4].astype(np.float64)
        values = np.stack([f["tensor"][i, plan["burgers_time_indices"], ::4] for i in ids]).astype(np.float64)
    atomic_save(
        dict(ids=ids, values=values, grid=grid, sha256=hashlib.sha256(values.tobytes()).hexdigest()),
        cache_file,
    )
    return values, grid


def make_plan():
    allen_parent = read(ROOT / "results/allen_interval_replication_v1/plan.json")
    allen_fresh = read(ROOT / "results/allen_cahn_fresh_confirmation_v2/summary.json")
    burg_conf = read(ROOT / "results/burgers_strength_confirmation_v2/plan.json")
    blind_171 = untouched_burgers_171_ids()

    sources = {
        name: file_hash(ROOT / name)
        for name in (
            "src/band_split_fno.py",
            "tests/test_band_split_fno.py",
            "scripts/run_band_split_1d.py",
            "docs/BAND_SPLIT_PINO_1D_V1.md",
            "src/time_fno.py",
            "src/periodic_position_fno.py",
            "src/physics_equations_v1.py",
        )
    }
    return dict(
        version="band_split_pino_1d_v1",
        source=sources,
        seeds=[0, 1, 2],
        warm_steps=1500,
        continuation_steps=750,
        allen=dict(
            parent_plan_sha256=file_hash(ROOT / "results/allen_interval_replication_v1/plan.json"),
            fresh_confirmation_data_sha256=allen_fresh["data_file_sha256"],
            condition="sparse",
            observed_columns=[0, 4],
            evaluation_columns=[1, 2, 3],
            length=2.0,
            time_lower=0.05,
            time_upper=0.5,
            tau=0.5,
            diffusion=0.01,
            reaction=5.0,
            resolved_max_mode=16,
            arms=dict(
                hard_ic_none=dict(active_terms={}, ema_every=0),
                hard_ic_pde_low=dict(active_terms={"pde_low": 1.0}, ema_every=25),
                hard_ic_curv_full=dict(active_terms={"curv_full": 1.0}, ema_every=25),
                band_split_dynamic=dict(active_terms={"pde_low": 1.0, "curv_tail": 0.3}, ema_every=25),
            ),
            parent_split_ref={k: allen_parent[k] for k in ("train_ids", "val_ids", "data_chunks")},
        ),
        burgers=dict(
            parent_data_plan_sha256=file_hash(ROOT / "results/physics_token_v1/plan.json"),
            observed_columns=[0, 1, 2, 3, 4],
            evaluation_columns=[1, 2, 3, 4],
            length=1.0,
            time_lower=0.1,
            time_upper=1.0,
            tau=1.0,
            diffusion=0.001 / float(np.pi),
            reaction=0.0,
            resolved_max_mode=16,
            arms=dict(
                hard_ic_none=dict(active_terms={}, ema_every=0),
                hard_ic_curv_low=dict(active_terms={"curv_low": 1.0}, ema_every=25),
                hard_ic_pde_low=dict(active_terms={"pde_low": 3.0}, ema_every=25),
                band_split_dynamic=dict(active_terms={"pde_low": 3.0, "curv_tail": 0.3}, ema_every=25),
            ),
            blind_holdout_count=171,
            blind_holdout_ids=blind_171,
        ),
        burgers_source_file=burg_conf["source_file"],
        burgers_dataset_sha256=burg_conf["dataset_sha256"],
        burgers_time_indices=burg_conf["time_indices"],
        burgers_times=burg_conf["times"],
    )


def evaluate_hard_ic_checkpoint(cp_path: Path, cfg: dict, x_raw: np.ndarray, times_np: np.ndarray, grid_np: np.ndarray, device: torch.device) -> np.ndarray:
    state = torch.load(cp_path, map_location="cpu", weights_only=False)
    model = make_backbone(cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    norm, scale = state["normalization"], float(state["scale"])
    x_norm = torch.tensor((x_raw - norm["mean"]) / norm["std"], dtype=torch.float32, device=device)
    x_phys = torch.tensor(x_raw, dtype=torch.float32, device=device)
    t_tensor = torch.tensor(times_np, dtype=torch.float32, device=device)
    g_tensor = torch.tensor(grid_np, dtype=torch.float32, device=device)
    preds = []
    with torch.no_grad():
        for bn, bp in zip(x_norm.split(16), x_phys.split(16)):
            preds.append(hard_ic_predict_grid(model, bn, bp, t_tensor, g_tensor, scale, float(cfg["tau"])))
    return torch.cat(preds, dim=0).cpu().numpy().astype(np.float64)


def evaluate_soft_burgers_checkpoint(cp_path: Path, x_raw: np.ndarray, times_np: np.ndarray, grid_np: np.ndarray, device: torch.device) -> np.ndarray:
    state = torch.load(cp_path, map_location="cpu", weights_only=False)
    c = state["identity"]["config"]
    model = TimeFNO1d(c["width"], c["modes"], c["layers"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    norm, scale = state["normalization"], float(state["scale"])
    x_norm = torch.tensor((x_raw - norm["mean"]) / norm["std"], dtype=torch.float32, device=device)
    t_tensor = torch.tensor(times_np, dtype=torch.float32, device=device)
    g_tensor = torch.tensor(grid_np, dtype=torch.float32, device=device)
    with torch.no_grad():
        pred = torch.cat([soft_predict(model, b, t_tensor, g_tensor) for b in x_norm.split(16)], dim=0).cpu().numpy()
    return pred.astype(np.float64) * scale + x_raw.mean(axis=1)[:, None, None]


def score_predictions(pred: np.ndarray, truth: np.ndarray, train_clean_x: np.ndarray, length: float, eval_cols: list[int], compute_free_energy: bool = False):
    e_field = trajectory_errors(pred, truth)
    be = band_errors(pred, truth, train_clean_x, length=length, columns=eval_cols)
    out = dict(
        primary_field=float(e_field[:, eval_cols].mean()),
        per_case_primary=e_field[:, eval_cols].mean(axis=1).tolist(),
        initial_t0_field=float(e_field[:, 0].mean()),
        final_time_field=float(e_field[:, -1].mean()),
        gradient_relative=float(be["gradient"]["relative_mean"]),
        curvature_relative=float(be["curvature"]["relative_mean"]),
        high_band_65_128_curvature_share=float(be["curvature"]["error_energy_shares"]["65_128"]),
    )
    if compute_free_energy:
        pred_E, _ = checked_energy(pred)
        ref_E, _ = checked_energy(truth)
        mae = np.abs(pred_E - ref_E)
        rises = int(np.sum(np.diff(pred_E, axis=-1) > 1e-8))
        out.update(
            free_energy_mae_5times=float(mae.mean()),
            free_energy_mae_interior=float(mae[:, eval_cols].mean()),
            free_energy_rises=rises,
        )
    return out


def bootstrap_ci(delta: np.ndarray, seed: int = 2026120755, replicates: int = 10000, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(replicates, len(delta)))
    means = delta[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return [float(lo), float(hi)]


def run(plan: dict):
    committed(OUT / "plan.json")
    for name, expected in plan["source"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Sealed source changed: {name}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plan_digest = digest(plan)

    # ---------- Part 1: 1D Periodic Allen-Cahn Endpoint Supervision ----------
    allen_parent = read(ROOT / "results/allen_interval_replication_v1/plan.json")
    clean_allen, allen_meta = load_cached_split(allen_parent)
    allen_arrays, obs_meta = observations(clean_allen, "sparse")
    allen_spec = plan["allen"]
    allen_base = dict(
        width=16, modes=16, layers=4, batch_size=16, weight_decay=1e-4,
        eval_every=250, checkpoint_every=50, lr_min=1e-5,
        pde="allen_cahn", position="periodic",
        length=allen_spec["length"],
        position_center=float(np.mean(allen_arrays["grid256"])),
        position_scale=float(np.std(allen_arrays["grid256"]) * np.sqrt(2.0)),
        diffusion=allen_spec["diffusion"], reaction=allen_spec["reaction"],
        resolved_max_mode=allen_spec["resolved_max_mode"],
        time_lower=allen_spec["time_lower"], time_upper=allen_spec["time_upper"],
        tau=allen_spec["tau"], observed_columns=allen_spec["observed_columns"],
        evaluation_columns=allen_spec["evaluation_columns"],
    )

    for seed in plan["seeds"]:
        w_cfg = dict(allen_base, seed=seed, steps=plan["warm_steps"], lr=1e-3)
        w_dir = OUT / f"allen_sparse/warm_s{seed}"
        train_hard_ic_warm(w_cfg, allen_arrays, dict(plan=plan_digest, task="allen", meta=allen_meta, obs=obs_meta), w_dir, device)
        for arm_name, arm_spec in allen_spec["arms"].items():
            c_cfg = dict(allen_base, seed=seed, steps=plan["continuation_steps"], lr=3e-4,
                         arm=arm_name, active_terms=arm_spec["active_terms"], ema_every=arm_spec["ema_every"])
            train_hard_ic_continuation(
                c_cfg, allen_arrays, dict(plan=plan_digest, task="allen", meta=allen_meta, obs=obs_meta),
                w_dir / "checkpoints/latest.pt", OUT / f"allen_sparse/{arm_name}_s{seed}", device,
            )

    # Score on the 200 fresh confirmation trajectories (320000..320199)
    fresh_npz = ROOT / "external_data/allen_cahn_fresh_confirmation_v2/confirmation_200.npz"
    if not fresh_npz.is_file():
        fresh_npz = ROOT.parent / "pde-physics-vs-smoothness-repro/results/allen_cahn_fresh_confirmation_v2/confirmation_data.npz"
    if file_hash(fresh_npz) != allen_spec["fresh_confirmation_data_sha256"]:
        raise ValueError("Allen-Cahn fresh 200 NPZ checksum mismatch")
    with np.load(fresh_npz, allow_pickle=False) as fz:
        allen_test_x = fz["x"].astype(np.float64)
        allen_test_y = fz["y"].astype(np.float64)
        allen_times = fz["times"].astype(np.float64)
        allen_grid = fz["grid"].astype(np.float64)

    allen_eval = {}
    allen_case_scores = {}
    for arm_name in allen_spec["arms"]:
        seed_metrics = []
        for seed in plan["seeds"]:
            cp = OUT / f"allen_sparse/{arm_name}_s{seed}/checkpoints/final.pt"
            pred = evaluate_hard_ic_checkpoint(cp, allen_base, allen_test_x, allen_times, allen_grid, device)
            m = score_predictions(pred, allen_test_y, clean_allen["train_x"], length=2.0, eval_cols=[1, 2, 3], compute_free_energy=True)
            seed_metrics.append(m)
        allen_case_scores[arm_name] = np.mean([m["per_case_primary"] for m in seed_metrics], axis=0)
        allen_eval[arm_name] = {
            k: float(np.mean([m[k] for m in seed_metrics]))
            for k in (
                "primary_field", "gradient_relative", "curvature_relative",
                "initial_t0_field", "final_time_field", "free_energy_mae_5times",
                "free_energy_mae_interior", "high_band_65_128_curvature_share",
            )
        }
        allen_eval[arm_name]["total_free_energy_rises"] = int(sum(m["free_energy_rises"] for m in seed_metrics))

    # Load archived historical soft-IC Allen sparse results on the exact same 200 cases for paired contrast
    hist_allen = read(ROOT / "results/allen_cahn_fresh_confirmation_v2/summary.json")["conditions"]["sparse"]["arms"]
    hist_energy = read(ROOT / "results/allen_energy_diagnostic_v1/summary.json")["groups"]["sparse"]
    hist_allen_cases = {}
    for h_arm in ("none", "full", "interval_uniform", "pointwise_nodes"):
        c_rows = [
            read(ROOT / f"results/allen_cahn_fresh_confirmation_v2/runs/sparse__{h_arm}__s{s}.json")["field"]["per_case_primary"]
            for s in (0, 1, 2)
        ]
        hist_allen_cases[h_arm] = np.mean(c_rows, axis=0)

    allen_contrasts = {}
    for comp_name, comp_vec in [
        ("vs_soft_pointwise_pde", hist_allen_cases["pointwise_nodes"]),
        ("vs_soft_full_curvature", hist_allen_cases["full"]),
        ("vs_hard_ic_pde_low", allen_case_scores["hard_ic_pde_low"]),
    ]:
        d = allen_case_scores["band_split_dynamic"] - comp_vec
        allen_contrasts[comp_name] = dict(
            mean_difference=float(d.mean()),
            relative_gain=float(-d.mean() / comp_vec.mean()),
            ci95=bootstrap_ci(d, seed=2026120760),
        )

    # ---------- Part 2: 1D Viscous Burgers + Final 171 Untouched Trajectories ----------
    burg_arrays, burg_meta = load_burgers_dev(read(ROOT / "results/physics_token_v1/plan.json"))
    burg_spec = plan["burgers"]
    burg_base = dict(
        width=16, modes=16, layers=4, batch_size=16, weight_decay=1e-4,
        eval_every=250, checkpoint_every=50, lr_min=1e-5,
        pde="burgers", position="linear",
        length=burg_spec["length"],
        diffusion=burg_spec["diffusion"], reaction=0.0,
        resolved_max_mode=burg_spec["resolved_max_mode"],
        time_lower=burg_spec["time_lower"], time_upper=burg_spec["time_upper"],
        tau=burg_spec["tau"], observed_columns=burg_spec["observed_columns"],
        evaluation_columns=burg_spec["evaluation_columns"],
    )

    for seed in plan["seeds"]:
        w_cfg = dict(burg_base, seed=seed, steps=plan["warm_steps"], lr=1e-3)
        w_dir = OUT / f"burgers/warm_s{seed}"
        train_hard_ic_warm(w_cfg, burg_arrays, dict(plan=plan_digest, task="burgers", meta=burg_meta), w_dir, device)
        for arm_name, arm_spec in burg_spec["arms"].items():
            c_cfg = dict(burg_base, seed=seed, steps=plan["continuation_steps"], lr=3e-4,
                         arm=arm_name, active_terms=arm_spec["active_terms"], ema_every=arm_spec["ema_every"])
            train_hard_ic_continuation(
                c_cfg, burg_arrays, dict(plan=plan_digest, task="burgers", meta=burg_meta),
                w_dir / "checkpoints/latest.pt", OUT / f"burgers/{arm_name}_s{seed}", device,
            )

    # Evaluate on the 171 untouched blind holdout trajectories
    blind_truth, blind_grid = load_burgers_171_fields(burg_spec["blind_holdout_ids"], plan)
    blind_x = blind_truth[:, 0]
    blind_times = np.asarray(plan["burgers_times"], dtype=np.float64)

    burgers_blind_eval = {}
    burgers_blind_cases = {}

    # Score new Hard-IC / Band-Split arms
    for arm_name in burg_spec["arms"]:
        seed_metrics = []
        for seed in plan["seeds"]:
            cp = OUT / f"burgers/{arm_name}_s{seed}/checkpoints/final.pt"
            pred = evaluate_hard_ic_checkpoint(cp, burg_base, blind_x, blind_times, blind_grid, device)
            m = score_predictions(pred, blind_truth, burg_arrays["train_x"], length=1.0, eval_cols=[1, 2, 3, 4])
            seed_metrics.append(m)
        burgers_blind_cases[arm_name] = np.mean([m["per_case_primary"] for m in seed_metrics], axis=0)
        burgers_blind_eval[arm_name] = {
            k: float(np.mean([m[k] for m in seed_metrics]))
            for k in ("primary_field", "gradient_relative", "curvature_relative", "initial_t0_field", "high_band_65_128_curvature_share")
        }

    # Score frozen historical soft-IC winners on the exact same 171 blind trajectories
    soft_sources = {
        "soft_data_only": [ROOT / f"results/fno_regularization_v1/none_r0_s{s}/checkpoints/final.pt" for s in (0, 1, 2)],
        "soft_curvature_r1": [ROOT / f"results/burgers_strength_extension_v1/curvature_r1_s{s}/checkpoints/final.pt" for s in (0, 1, 2)],
        "soft_physics_r3": [ROOT / f"results/burgers_strength_extension_v1/physics_r3_s{s}/checkpoints/final.pt" for s in (0, 1, 2)],
    }
    for soft_name, cps in soft_sources.items():
        seed_metrics = []
        for cp in cps:
            pred = evaluate_soft_burgers_checkpoint(cp, blind_x, blind_times, blind_grid, device)
            m = score_predictions(pred, blind_truth, burg_arrays["train_x"], length=1.0, eval_cols=[1, 2, 3, 4])
            seed_metrics.append(m)
        burgers_blind_cases[soft_name] = np.mean([m["per_case_primary"] for m in seed_metrics], axis=0)
        burgers_blind_eval[soft_name] = {
            k: float(np.mean([m[k] for m in seed_metrics]))
            for k in ("primary_field", "gradient_relative", "curvature_relative", "initial_t0_field", "high_band_65_128_curvature_share")
        }

    burgers_contrasts = {}
    for comp_name in ("soft_data_only", "soft_curvature_r1", "soft_physics_r3", "hard_ic_none", "hard_ic_pde_low"):
        d = burgers_blind_cases["band_split_dynamic"] - burgers_blind_cases[comp_name]
        burgers_contrasts[f"band_split_minus_{comp_name}"] = dict(
            mean_difference=float(d.mean()),
            relative_gain=float(-d.mean() / burgers_blind_cases[comp_name].mean()),
            ci95=bootstrap_ci(d, seed=2026120770),
        )

    summary = dict(
        plan_sha256=file_hash(OUT / "plan.json"),
        allen_sparse_200_confirmation=dict(
            new_hard_ic_arms=allen_eval,
            historical_soft_arms={
                h: dict(
                    primary_field=hist_allen[h]["mean"],
                    gradient_relative=hist_allen[h]["gradient_relative_mean"],
                    curvature_relative=hist_allen[h]["curvature_relative_mean"],
                    initial_t0_field=hist_allen[h]["initial_mean"],
                    free_energy_mae_5times=hist_energy[h]["mean_absolute"],
                )
                for h in ("none", "full", "interval_uniform", "pointwise_nodes")
            },
            paired_contrasts=allen_contrasts,
        ),
        burgers_171_untouched_blind_confirmation=dict(
            trajectories=171,
            arms=burgers_blind_eval,
            paired_contrasts=burgers_contrasts,
        ),
        blind_171_consumed=True,
    )
    atomic_json(OUT / "summary.json", summary)
    print("STAGE C 1D SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "run"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "training.lock"), timeout=0):
        p = make_plan()
        locked_json(OUT / "plan.json", p)
        if args.stage == "run":
            run(p)
