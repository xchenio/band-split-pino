"""JCP Reinforcement 1 runner: Factorial isolation of Hard-IC failure mechanisms and
Conservation-Preserving Convex Relaxation Hard-IC + Band-Split Dynamic PINO on 1D Burgers.
"""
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
from scripts.field_derivative_diagnostics import band_errors
from scripts.objective_modal_core import sample_weights
from scripts.physics_token_core import trajectory_errors
from scripts.run_incremental_modal import committed
from scripts.run_physics_token import load_data as load_burgers_dev
from scripts.run_public_pod_readout import learning_rate
from scripts.run_public_ridge_residual import digest, event, git_commit, locked_json
from scripts.time_fno_baseline import predict as soft_predict
from src.band_split_fno import ema_multiplier_update
from src.filtered_hard_ic_fno import (
    generalized_band_split_terms,
    generalized_ic_predict_grid,
)
from src.public_benchmark import atomic_json, file_hash
from src.resume import atomic_save, random_state, restore_random
from src.time_fno import TimeFNO1d
from src.utils import env_fingerprint, set_seed

OUT = ROOT / "results/burgers_filtered_hard_ic_v1"
CACHE = ROOT / "external_data/burgers_filtered_hard_ic_v1"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def grad_norm(loss: torch.Tensor, model: torch.nn.Module) -> float:
    grads = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True, allow_unused=True)
    sq = sum(g.abs().square().sum() for g in grads if g is not None)
    return float(torch.sqrt(sq).detach())


def make_plan():
    p_tok = read(ROOT / "results/physics_token_v1/plan.json")
    sources = {
        name: file_hash(ROOT / name)
        for name in (
            "src/filtered_hard_ic_fno.py",
            "tests/test_filtered_hard_ic_fno.py",
            "src/band_split_fno.py",
            "scripts/run_burgers_filtered_hard_ic.py",
            "docs/BURGERS_FILTERED_HARD_IC_V1.md",
            "src/time_fno.py",
            "src/physics_equations_v1.py",
        )
    }
    return dict(
        version="burgers_filtered_hard_ic_v1",
        scope="mechanistic_development_split_ablation_all_10000_pdebench_ids_registered",
        source=sources,
        parent_data_plan_sha256=file_hash(ROOT / "results/physics_token_v1/plan.json"),
        dataset_source=p_tok["dataset_source"],
        dataset_sha256=p_tok["dataset_sha256"],
        val_ids=p_tok["val_ids"],
        seeds=[0, 1, 2],
        width=16,
        modes=16,
        layers=4,
        resolved_max_mode=16,
        diffusion=0.001 / float(np.pi),
        length=1.0,
        time_lower=0.1,
        time_upper=1.0,
        observed_columns=[0, 1, 2, 3, 4],
        evaluation_columns=[1, 2, 3, 4],
        early_transient_dense_indices=list(range(1, 20)),
        warm_steps=1500,
        continuation_steps=750,
        batch_size=16,
        warm_lr=1e-3,
        cont_lr=3e-4,
        lr_min=1e-5,
        weight_decay=1e-4,
        eval_every=250,
        checkpoint_every=50,
        warm_families=dict(
            warm_soft=dict(ansatz_kind="soft", tau=1.0),
            warm_naive_hard=dict(ansatz_kind="naive_hard_tanh", tau=1.0),
            warm_fast_gate_hard=dict(ansatz_kind="fast_gate_hard_exp", tau=0.05),
            warm_convex_relax_hard=dict(ansatz_kind="convex_relax_hard", tau=0.05),
        ),
        arms=dict(
            soft_band_split=dict(
                warm="warm_soft", ansatz_kind="soft", tau=1.0,
                active_terms={"pde_low": 3.0, "curv_tail": 0.3}, ema_every=25,
            ),
            naive_hard_ic_band_split=dict(
                warm="warm_naive_hard", ansatz_kind="naive_hard_tanh", tau=1.0,
                active_terms={"pde_low": 3.0, "curv_tail": 0.3}, ema_every=25,
            ),
            fast_gate_hard_ic_band_split=dict(
                warm="warm_fast_gate_hard", ansatz_kind="fast_gate_hard_exp", tau=0.05,
                active_terms={"pde_low": 3.0, "curv_tail": 0.3}, ema_every=25,
            ),
            relax_hard_ic_data_only=dict(
                warm="warm_convex_relax_hard", ansatz_kind="convex_relax_hard", tau=0.05,
                active_terms={}, ema_every=0,
            ),
            relax_hard_ic_band_split=dict(
                warm="warm_convex_relax_hard", ansatz_kind="convex_relax_hard", tau=0.05,
                active_terms={"pde_low": 3.0, "curv_tail": 0.3}, ema_every=25,
            ),
        ),
        primary_contrasts=[
            ["gate_conditioning_gain", "fast_gate_hard_ic_band_split", "naive_hard_ic_band_split"],
            ["ic_relaxation_gain", "relax_hard_ic_band_split", "fast_gate_hard_ic_band_split"],
            ["total_hard_ic_recovery", "relax_hard_ic_band_split", "naive_hard_ic_band_split"],
            ["band_split_gain_within_relax_hard_ic", "relax_hard_ic_band_split", "relax_hard_ic_data_only"],
            ["relax_hard_ic_vs_soft_physics_r3", "relax_hard_ic_band_split", "soft_physics_r3"],
            ["relax_hard_ic_vs_soft_curvature_r1", "relax_hard_ic_band_split", "soft_curvature_r1"],
            ["relax_hard_ic_vs_soft_band_split", "relax_hard_ic_band_split", "soft_band_split"],
            ["soft_band_split_vs_soft_physics_r3", "soft_band_split", "soft_physics_r3"],
        ],
        bootstrap_seed=2026120801,
        bootstrap_replicates=10000,
    )


def load_val200_dense201(plan: dict):
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE / "val200_dense201.pt"
    val_ids = [int(i) for i in plan["val_ids"]]
    if cache_path.exists():
        obj = torch.load(cache_path, map_location="cpu", weights_only=False)
        if obj["ids"] == val_ids and obj["sha256"] == hashlib.sha256(obj["values"].tobytes()).hexdigest():
            return obj["values"], obj["times"], obj["grid"]
    src = Path(plan["dataset_source"])
    if not src.is_absolute():
        src = ROOT / src
    if file_hash(src) != plan["dataset_sha256"]:
        raise ValueError("Burgers HDF5 checksum mismatch")
    with h5py.File(src, "r") as f:
        times = f["t-coordinate"][:].astype(np.float64)
        grid = f["x-coordinate"][::4].astype(np.float64)
        values = np.stack([f["tensor"][i, :, ::4] for i in val_ids]).astype(np.float64)
    atomic_save(
        dict(ids=val_ids, values=values, times=times, grid=grid, sha256=hashlib.sha256(values.tobytes()).hexdigest()),
        cache_path,
    )
    return values, times, grid


def train_generalized_warm(c: dict, arrays: dict, context: dict, folder: Path, device: torch.device):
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
        print("[skip]", folder.name, flush=True)
        return res

    raw_tr = np.asarray(arrays["train_x"], dtype=float)
    truth_tr = np.asarray(arrays["train_y"], dtype=float)
    norm = dict(mean=float(raw_tr.mean()), std=float(raw_tr.std()))
    scale = float(truth_tr.std())
    n = raw_tr.shape[-1]
    nt = truth_tr.shape[1]

    x_norm = {
        s: torch.tensor((np.asarray(arrays[s + "_x"], dtype=float) - norm["mean"]) / norm["std"],
                        dtype=torch.float32, device=device)
        for s in ("train", "val")
    }
    x_phys = {
        s: torch.tensor(np.asarray(arrays[s + "_x"], dtype=float), dtype=torch.float32, device=device)
        for s in ("train", "val")
    }
    times_t = torch.tensor(np.asarray(arrays["times"], dtype=float), dtype=torch.float32, device=device)
    coords = torch.tensor(np.asarray(arrays["grid256"], dtype=float), dtype=torch.float32, device=device)
    target_phys = torch.tensor(truth_tr, dtype=torch.float32, device=device)
    w_flat, _ = sample_weights(truth_tr.reshape(-1, n), "normalized")
    weights = torch.tensor(w_flat.reshape(len(raw_tr), nt, 1), dtype=torch.float32, device=device)

    # Bit-identical seed & RNG stream to historical time_fno_baseline.py
    set_seed(c["seed"] + 2000)
    model = TimeFNO1d(c["width"], c["modes"], c["layers"]).to(device)
    initial = hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    rng = np.random.default_rng(c["seed"] + 3000)

    step, seconds, history = 0, 0.0, []
    bh = hashlib.sha256(b"").hexdigest()
    cp_path = folder / "checkpoints/latest.pt"
    if cp_path.exists():
        cp = torch.load(cp_path, map_location="cpu", weights_only=False)
        if cp["identity"] != identity or cp["initial"] != initial:
            raise ValueError("warm checkpoint mismatch")
        model.load_state_dict(cp["model"])
        optimizer.load_state_dict(cp["optimizer"])
        restore_random(cp["rng"], rng)
        step, seconds, history, bh = cp["step"], cp["seconds"], cp["history"], cp["batch_hash"]

    atomic_json(manifest, dict(identity=identity, status="running", git_commit=git_commit()))
    ansatz_kind = c["ansatz_kind"]
    tau = float(c["tau"])
    eval_cols = c["evaluation_columns"]

    def evaluate():
        model.eval()
        scores = {}
        with torch.no_grad():
            for split in ("train", "val"):
                preds = [
                    generalized_ic_predict_grid(model, bn, bp, times_t, coords, scale, ansatz_kind, tau)
                    for bn, bp in zip(x_norm[split].split(16), x_phys[split].split(16))
                ]
                pred_np = torch.cat(preds, dim=0).cpu().numpy().astype(float)
                e = trajectory_errors(pred_np, arrays[split + "_y"])
                scores[split] = dict(
                    primary=float(e[:, eval_cols].mean()),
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
        rng.uniform(0.0, 1.0, size=(32, 2))  # Exact minibatch stream match with time_fno_baseline.py
        bh = hashlib.sha256(bytes.fromhex(bh) + idx.astype("<i8").tobytes()).hexdigest()
        optimizer.param_groups[0]["lr"] = learning_rate(c, step)
        optimizer.zero_grad(set_to_none=True)
        pred_obs = generalized_ic_predict_grid(
            model, x_norm["train"][idx], x_phys["train"][idx], times_t, coords, scale, ansatz_kind, tau
        )
        loss = (weights[idx] * ((pred_obs - target_phys[idx]) / scale).square()).mean()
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


def train_generalized_continuation(c: dict, arrays: dict, context: dict, warm_path: Path, folder: Path, device: torch.device):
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
    n = raw_tr.shape[-1]
    nt = truth_tr.shape[1]

    x_norm = {
        s: torch.tensor((np.asarray(arrays[s + "_x"], dtype=float) - norm["mean"]) / norm["std"],
                        dtype=torch.float32, device=device)
        for s in ("train", "val")
    }
    x_phys = {
        s: torch.tensor(np.asarray(arrays[s + "_x"], dtype=float), dtype=torch.float32, device=device)
        for s in ("train", "val")
    }
    times_t = torch.tensor(np.asarray(arrays["times"], dtype=float), dtype=torch.float32, device=device)
    coords = torch.tensor(np.asarray(arrays["grid256"], dtype=float), dtype=torch.float32, device=device)
    target_phys = torch.tensor(truth_tr, dtype=torch.float32, device=device)
    w_flat, _ = sample_weights(truth_tr.reshape(-1, n), "normalized")
    weights = torch.tensor(w_flat.reshape(len(raw_tr), nt, 1), dtype=torch.float32, device=device)

    set_seed(c["seed"] + 2000)
    model = TimeFNO1d(c["width"], c["modes"], c["layers"]).to(device)
    model.load_state_dict(warm["model"])
    initial = hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    optimizer.load_state_dict(warm["optimizer"])
    rng = np.random.default_rng()
    restore_random(warm["rng"], rng)
    crng = np.random.default_rng(c["seed"] + 4000)  # Exact collocation stream match with fno_regularization_core.py

    ansatz_kind = c["ansatz_kind"]
    tau = float(c["tau"])
    probe = np.arange(min(16, len(raw_tr)))
    pt = torch.linspace(float(c["time_lower"]), float(c["time_upper"]), len(probe), device=device)
    pred_p = generalized_ic_predict_grid(model, x_norm["train"][probe], x_phys["train"][probe], times_t, coords, scale, ansatz_kind, tau)
    data_p = (weights[probe] * ((pred_p - target_phys[probe]) / scale).square()).mean()
    terms_p = generalized_band_split_terms(model, x_norm["train"][probe], x_phys["train"][probe], pt, coords, scale, c)
    g_data = grad_norm(data_p, model)
    p_norms = {k: grad_norm(v, model) for k, v in terms_p.items()}
    unit_weights = {k: g_data / max(v, 1e-12) for k, v in p_norms.items()}
    calibration = dict(data_gradient_norm=g_data, penalty_gradient_norms=p_norms, unit_weights=unit_weights)
    del data_p, terms_p, pred_p

    active_terms = c["active_terms"]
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
                preds = [
                    generalized_ic_predict_grid(model, bn, bp, times_t, coords, scale, ansatz_kind, tau)
                    for bn, bp in zip(x_norm[split].split(16), x_phys[split].split(16))
                ]
                pred_np = torch.cat(preds, dim=0).cpu().numpy().astype(float)
                e = trajectory_errors(pred_np, arrays[split + "_y"])
                scores[split] = dict(
                    primary=float(e[:, eval_cols].mean()),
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
        rng.uniform(0.0, 1.0, size=(32, 2))
        qt = crng.uniform(float(c["time_lower"]), float(c["time_upper"]), len(idx)).astype("<f4")
        bh = hashlib.sha256(bytes.fromhex(bh) + idx.astype("<i8").tobytes()).hexdigest()
        ch = hashlib.sha256(bytes.fromhex(ch) + qt.tobytes()).hexdigest()

        optimizer.param_groups[0]["lr"] = learning_rate(c, step)
        optimizer.zero_grad(set_to_none=True)
        pred_obs = generalized_ic_predict_grid(
            model, x_norm["train"][idx], x_phys["train"][idx], times_t, coords, scale, ansatz_kind, tau
        )
        dl = (weights[idx] * ((pred_obs - target_phys[idx]) / scale).square()).mean()
        if mults:
            terms = generalized_band_split_terms(
                model, x_norm["train"][idx], x_phys["train"][idx], torch.tensor(qt, device=device), coords, scale, c
            )
            if ema_every > 0 and step > 0 and (step % ema_every == 0):
                gd_now = grad_norm(dl, model)
                for k in list(mults.keys()):
                    gp_now = grad_norm(terms[k], model)
                    mults[k] = ema_multiplier_update(
                        mults[k], gd_now, gp_now, float(active_terms[k]), unit_weights[k], ema_decay=0.8
                    )
            loss = dl + sum(mults[k] * terms[k] for k in mults)
        else:
            loss = dl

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


def predict_generalized_checkpoint(cp_path: Path, ansatz_kind: str, tau: float, x_raw: np.ndarray, times_np: np.ndarray, grid_np: np.ndarray, device: torch.device) -> np.ndarray:
    state = torch.load(cp_path, map_location="cpu", weights_only=False)
    c = state["identity"]["config"]
    model = TimeFNO1d(c["width"], c["modes"], c["layers"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    norm, scale = state["normalization"], float(state["scale"])
    xn = torch.tensor((x_raw - norm["mean"]) / norm["std"], dtype=torch.float32, device=device)
    xp = torch.tensor(x_raw, dtype=torch.float32, device=device)
    tt = torch.tensor(times_np, dtype=torch.float32, device=device)
    gg = torch.tensor(grid_np, dtype=torch.float32, device=device)
    preds = []
    with torch.no_grad():
        for bn, bp in zip(xn.split(8), xp.split(8)):
            preds.append(generalized_ic_predict_grid(model, bn, bp, tt, gg, scale, ansatz_kind, tau))
    return torch.cat(preds, dim=0).cpu().numpy().astype(np.float64)


def predict_historical_soft_checkpoint(cp_path: Path, x_raw: np.ndarray, times_np: np.ndarray, grid_np: np.ndarray, device: torch.device) -> np.ndarray:
    state = torch.load(cp_path, map_location="cpu", weights_only=False)
    c = state["identity"]["config"]
    model = TimeFNO1d(c["width"], c["modes"], c["layers"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    norm, scale = state["normalization"], float(state["scale"])
    xn = torch.tensor((x_raw - norm["mean"]) / norm["std"], dtype=torch.float32, device=device)
    tt = torch.tensor(times_np, dtype=torch.float32, device=device)
    gg = torch.tensor(grid_np, dtype=torch.float32, device=device)
    preds = []
    with torch.no_grad():
        for bn in xn.split(8):
            preds.append(soft_predict(model, bn, tt, gg))
    raw_np = torch.cat(preds, dim=0).cpu().numpy().astype(np.float64)
    return raw_np * scale + x_raw.mean(axis=1)[:, None, None]


def bootstrap_ci(delta: np.ndarray, seed: int, replicates: int = 10000, alpha: float = 0.05):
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
    arrays, meta = load_burgers_dev(read(ROOT / "results/physics_token_v1/plan.json"))
    dense_y, dense_times, dense_grid = load_val200_dense201(plan)
    np.testing.assert_allclose(dense_grid, arrays["grid256"], atol=1e-7)
    np.testing.assert_allclose(dense_y[:, 0], arrays["val_x"], atol=1e-6)

    plan_digest = digest(plan)
    base_cfg = dict(
        width=plan["width"],
        modes=plan["modes"],
        layers=plan["layers"],
        batch_size=plan["batch_size"],
        weight_decay=plan["weight_decay"],
        lr_min=plan["lr_min"],
        eval_every=plan["eval_every"],
        checkpoint_every=plan["checkpoint_every"],
        pde="burgers",
        length=plan["length"],
        diffusion=plan["diffusion"],
        reaction=0.0,
        resolved_max_mode=plan["resolved_max_mode"],
        time_lower=plan["time_lower"],
        time_upper=plan["time_upper"],
        observed_columns=plan["observed_columns"],
        evaluation_columns=plan["evaluation_columns"],
    )

    # 1. Train 4 warm-start families across 3 seeds with bit-identical initialization & minibatch hashes
    warm_hashes = {}
    for w_name, w_spec in plan["warm_families"].items():
        for seed in plan["seeds"]:
            w_cfg = dict(
                base_cfg,
                seed=seed,
                warm_family=w_name,
                ansatz_kind=w_spec["ansatz_kind"],
                tau=w_spec["tau"],
                steps=plan["warm_steps"],
                lr=plan["warm_lr"],
            )
            r = train_generalized_warm(
                w_cfg, arrays, dict(plan=plan_digest, meta=meta, warm=w_name), OUT / f"{w_name}_s{seed}", device
            )
            sig = (r["initial"], r["batch_hash"], r["parameters_real"])
            if seed in warm_hashes and warm_hashes[seed] != sig:
                raise ValueError(f"Warm pairing mismatch at seed {seed}")
            warm_hashes[seed] = sig

    # 2. Train 5 continuation arms across 3 seeds with bit-identical collocation hashes
    cont_hashes = {}
    for arm_name, arm_spec in plan["arms"].items():
        for seed in plan["seeds"]:
            c_cfg = dict(
                base_cfg,
                seed=seed,
                arm=arm_name,
                ansatz_kind=arm_spec["ansatz_kind"],
                tau=arm_spec["tau"],
                active_terms=arm_spec["active_terms"],
                ema_every=arm_spec["ema_every"],
                steps=plan["continuation_steps"],
                lr=plan["cont_lr"],
            )
            w_cp = OUT / f"{arm_spec['warm']}_s{seed}/checkpoints/latest.pt"
            r = train_generalized_continuation(
                c_cfg, arrays, dict(plan=plan_digest, meta=meta, warm=arm_spec["warm"]),
                w_cp, OUT / f"{arm_name}_s{seed}", device,
            )
            csig = (r["batch_hash"], r["collocation_hash"])
            if seed in cont_hashes and cont_hashes[seed] != csig:
                raise ValueError(f"Continuation pairing mismatch at seed {seed}")
            cont_hashes[seed] = csig

    # 3. Evaluate all 5 new arms + 3 frozen historical Soft-IC arms on standard 5 times & dense 201 times
    val_x = np.asarray(arrays["val_x"], dtype=np.float64)
    val_y5 = np.asarray(arrays["val_y"], dtype=np.float64)
    times5 = np.asarray(arrays["times"], dtype=np.float64)
    train_x = np.asarray(arrays["train_x"], dtype=np.float64)
    eval_cols = plan["evaluation_columns"]
    early_idx = plan["early_transient_dense_indices"]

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
    case_dense201 = {}
    case_early19 = {}

    for arm_name, spec in all_sources.items():
        seed_rows = []
        for cp in spec["cps"]:
            if spec["kind"] == "generalized":
                pred5 = predict_generalized_checkpoint(cp, spec["ansatz_kind"], spec["tau"], val_x, times5, dense_grid, device)
                pred201 = predict_generalized_checkpoint(cp, spec["ansatz_kind"], spec["tau"], val_x, dense_times, dense_grid, device)
            else:
                pred5 = predict_historical_soft_checkpoint(cp, val_x, times5, dense_grid, device)
                pred201 = predict_historical_soft_checkpoint(cp, val_x, dense_times, dense_grid, device)

            e5 = trajectory_errors(pred5, val_y5)
            e201 = trajectory_errors(pred201, dense_y)
            be = band_errors(pred5, val_y5, train_x, length=1.0, columns=eval_cols)
            seed_rows.append(dict(
                primary_field=float(e5[:, eval_cols].mean()),
                per_case_primary=e5[:, eval_cols].mean(axis=1),
                initial_t0_field=float(e5[:, 0].mean()),
                by_time5=e5.mean(axis=0),
                early_transient_19_field=float(e201[:, early_idx].mean()),
                per_case_early19=e201[:, early_idx].mean(axis=1),
                dense_201_all_field=float(e201.mean()),
                per_case_dense201=e201.mean(axis=1),
                gradient_relative=float(be["gradient"]["relative_mean"]),
                curvature_relative=float(be["curvature"]["relative_mean"]),
                high_band_65_128_curvature_share=float(be["curvature"]["error_energy_shares"]["65_128"]),
            ))

        case_primary[arm_name] = np.mean([r["per_case_primary"] for r in seed_rows], axis=0)
        case_early19[arm_name] = np.mean([r["per_case_early19"] for r in seed_rows], axis=0)
        case_dense201[arm_name] = np.mean([r["per_case_dense201"] for r in seed_rows], axis=0)

        arm_summaries[arm_name] = dict(
            primary_field=float(np.mean([r["primary_field"] for r in seed_rows])),
            per_seed_primary=[float(r["primary_field"]) for r in seed_rows],
            initial_t0_field=float(np.mean([r["initial_t0_field"] for r in seed_rows])),
            early_transient_0p005_0p095_field=float(np.mean([r["early_transient_19_field"] for r in seed_rows])),
            dense_201_continuous_field=float(np.mean([r["dense_201_all_field"] for r in seed_rows])),
            by_time_5=[float(v) for v in np.mean([r["by_time5"] for r in seed_rows], axis=0)],
            gradient_relative=float(np.mean([r["gradient_relative"] for r in seed_rows])),
            curvature_relative=float(np.mean([r["curvature_relative"] for r in seed_rows])),
            high_band_65_128_curvature_share=float(np.mean([r["high_band_65_128_curvature_share"] for r in seed_rows])),
        )

    contrasts = {}
    for offset, (cname, left, right) in enumerate(plan["primary_contrasts"]):
        dp = case_primary[left] - case_primary[right]
        de = case_early19[left] - case_early19[right]
        dd = case_dense201[left] - case_dense201[right]
        contrasts[cname] = dict(
            left=left,
            right=right,
            primary_4time_difference=float(dp.mean()),
            primary_4time_relative_gain=float(-dp.mean() / case_primary[right].mean()),
            primary_4time_ci95=bootstrap_ci(dp, plan["bootstrap_seed"] + offset, plan["bootstrap_replicates"]),
            early_transient_difference=float(de.mean()),
            early_transient_ci95=bootstrap_ci(de, plan["bootstrap_seed"] + 100 + offset, plan["bootstrap_replicates"]),
            dense_201_difference=float(dd.mean()),
            dense_201_ci95=bootstrap_ci(dd, plan["bootstrap_seed"] + 200 + offset, plan["bootstrap_replicates"]),
        )

    summary = dict(
        plan_sha256=file_hash(OUT / "plan.json"),
        scope=plan["scope"],
        val_trajectories=len(val_x),
        pairing_verified=True,
        arms=arm_summaries,
        contrasts=contrasts,
    )
    atomic_json(OUT / "summary.json", summary)
    print("JCP REINFORCEMENT 1 SUMMARY:", json.dumps(summary, indent=2), flush=True)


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
