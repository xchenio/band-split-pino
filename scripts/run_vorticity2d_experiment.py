"""Stage B1 & B2 runner: 2D Periodic Vorticity Navier-Stokes (Kolmogorov flow) solver QA,
data generation, paired TimeFNO2d training, and multi-scale physical evaluation.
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
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_incremental_modal import committed
from scripts.run_public_pod_readout import learning_rate
from scripts.run_public_ridge_residual import digest, event, git_commit, locked_json
from src.band_split_fno import ema_multiplier_update
from src.public_benchmark import atomic_json, file_hash
from src.resume import atomic_save, random_state, restore_random
from src.utils import env_fingerprint, set_seed
from src.vorticity2d_fno import (
    TimeFNO2d,
    downsample_spectral_2d,
    enstrophy_np,
    kolmogorov_forcing,
    predict_field_2d,
    radial_kinetic_energy_spectrum_np,
    sample_initial_vorticity,
    solve_vorticity_trajectories,
    vorticity_penalties_2d,
    vorticity_to_velocity_np,
)

OUT = ROOT / "results/vorticity2d_fno_v1"
DATA_DIR = ROOT / "external_data/vorticity2d_fno_v1"
TIMES = [0.0, 0.25, 0.5, 0.75, 1.0]
QA_IDS = list(range(500000, 500008))
TRAIN_IDS = list(range(510000, 510060))
VAL_IDS = list(range(520000, 520040))
TEST_IDS = list(range(530000, 530100))


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def grad_norm(loss: torch.Tensor, model: torch.nn.Module) -> float:
    grads = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True, allow_unused=True)
    sq = sum(g.abs().square().sum() for g in grads if g is not None)
    return float(torch.sqrt(sq).detach())


def make_plan():
    sources = {
        name: file_hash(ROOT / name)
        for name in (
            "src/vorticity2d_fno.py",
            "tests/test_vorticity2d_fno.py",
            "src/band_split_fno.py",
            "scripts/run_vorticity2d_experiment.py",
            "docs/VORTICITY2D_FNO_V1.md",
            "src/resume.py",
        )
    }
    return dict(
        version="vorticity2d_fno_v1",
        source=sources,
        pde="vorticity_navier_stokes_2d_kolmogorov",
        domain="[0, 1)^2 periodic",
        diffusion=1e-3,
        forcing_amplitude=0.1,
        fine_solver_nx=128,
        target_nx=64,
        solver_dt=2e-3,
        times=TIMES,
        observed_columns=[0, 4],
        evaluation_columns=[1, 2, 3],
        qa_ids=QA_IDS,
        train_ids=TRAIN_IDS,
        val_ids=VAL_IDS,
        confirmation_ids=TEST_IDS,
        seeds=[0, 1, 2],
        width=20,
        modes=8,
        layers=4,
        resolved_max_mode=8,
        warm_steps=1000,
        continuation_steps=500,
        batch_size=12,
        warm_lr=1e-3,
        cont_lr=3e-4,
        lr_min=1e-5,
        weight_decay=1e-4,
        eval_every=250,
        checkpoint_every=50,
        arms=dict(
            soft_data_only=dict(hard_ic=False, active_terms={}, ema_every=0),
            soft_curv_full=dict(hard_ic=False, active_terms={"curv_full": 1.0}, ema_every=0),
            soft_pde_low=dict(hard_ic=False, active_terms={"pde_low": 1.0}, ema_every=0),
            soft_band_split_2d=dict(hard_ic=False, active_terms={"pde_low": 1.0, "curv_tail": 0.3}, ema_every=25),
            hard_ic_data_only=dict(hard_ic=True, active_terms={}, ema_every=0),
            band_split_dynamic_2d=dict(hard_ic=True, active_terms={"pde_low": 1.0, "curv_tail": 0.3}, ema_every=25),
        ),
        primary_contrasts=[
            ["soft_pde_low_minus_soft_curv_full", "soft_pde_low", "soft_curv_full"],
            ["soft_band_split_minus_soft_curv_full", "soft_band_split_2d", "soft_curv_full"],
            ["soft_band_split_minus_soft_pde_low", "soft_band_split_2d", "soft_pde_low"],
            ["band_split_minus_soft_curv_full", "band_split_dynamic_2d", "soft_curv_full"],
            ["band_split_minus_soft_pde_low", "band_split_dynamic_2d", "soft_pde_low"],
            ["band_split_minus_hard_ic_data_only", "band_split_dynamic_2d", "hard_ic_data_only"],
        ],
        bootstrap_seed=2026120788,
        bootstrap_replicates=10000,
    )


def run_solver_qa_and_prepare_data(plan: dict):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    qa_path = OUT / "solver_qa.json"
    if not qa_path.exists():
        w0_64 = sample_initial_vorticity(plan["qa_ids"], nx=64)
        w0_128 = sample_initial_vorticity(plan["qa_ids"], nx=128)
        np.testing.assert_allclose(downsample_spectral_2d(w0_128, 64), w0_64, atol=1e-13, rtol=1e-13)

        sol_64_dt2 = solve_vorticity_trajectories(w0_64, TIMES, nu=plan["diffusion"], dt=2e-3)
        sol_64_dt1 = solve_vorticity_trajectories(w0_64, TIMES, nu=plan["diffusion"], dt=1e-3)
        sol_128_dt2 = downsample_spectral_2d(
            solve_vorticity_trajectories(w0_128, TIMES, nu=plan["diffusion"], dt=2e-3), 64
        )
        sol_128_dt1 = downsample_spectral_2d(
            solve_vorticity_trajectories(w0_128, TIMES, nu=plan["diffusion"], dt=1e-3), 64
        )

        denom = np.maximum(np.linalg.norm(sol_128_dt1.reshape(len(QA_IDS), 5, -1), axis=-1), 1e-12)
        time_ref_err = float(np.max(
            np.linalg.norm((sol_128_dt2 - sol_128_dt1).reshape(len(QA_IDS), 5, -1), axis=-1) / denom
        ))
        space_ref_err = float(np.max(
            np.linalg.norm((sol_64_dt1 - sol_128_dt1).reshape(len(QA_IDS), 5, -1), axis=-1) / denom
        ))
        if time_ref_err > 1e-5 or space_ref_err > 5e-3:
            raise ValueError(f"2D solver QA failed tolerances: dt_err={time_ref_err}, dx_err={space_ref_err}")
        qa_record = dict(
            qa_ids=plan["qa_ids"],
            max_relative_time_refinement_128=time_ref_err,
            max_relative_space_64_vs_128=space_ref_err,
            status="passed",
        )
        atomic_json(qa_path, qa_record)
        print("2D SOLVER QA PASSED:", qa_record, flush=True)

    datasets = {}
    for split_name, ids in [("train", plan["train_ids"]), ("val", plan["val_ids"]), ("test", plan["confirmation_ids"])]:
        npz_path = DATA_DIR / f"{split_name}_{len(ids)}.npz"
        if not npz_path.exists():
            print(f"Generating 2D vorticity {split_name} ({len(ids)} cases at 128x128 -> 64x64)...", flush=True)
            t0 = time.perf_counter()
            chunks = []
            for start in range(0, len(ids), 20):
                sub_ids = ids[start : start + 20]
                w0_fine = sample_initial_vorticity(sub_ids, nx=plan["fine_solver_nx"])
                traj_fine = solve_vorticity_trajectories(
                    w0_fine, TIMES, nu=plan["diffusion"], dt=plan["solver_dt"], forcing_amp=plan["forcing_amplitude"]
                )
                chunks.append(downsample_spectral_2d(traj_fine, plan["target_nx"]).astype(np.float32))
            y = np.concatenate(chunks, axis=0)
            tmp = npz_path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, ids=np.array(ids, dtype=np.int64), x=y[:, 0], y=y, times=np.array(TIMES))
            tmp.replace(npz_path)
            print(f"Saved {npz_path.name} in {time.perf_counter() - t0:.1f}s", flush=True)
        with np.load(npz_path, allow_pickle=False) as d:
            datasets[split_name] = dict(
                ids=d["ids"].tolist(),
                x=d["x"].astype(np.float64),
                y=d["y"].astype(np.float64),
                sha256=file_hash(npz_path),
            )
    return datasets


def rel_l2_2d(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-(case, time) relative L2 error over 2D spatial grid -> shape (N, Nt)."""
    b, nt = truth.shape[0], truth.shape[1]
    diff = np.linalg.norm((pred - truth).reshape(b, nt, -1), axis=-1)
    den = np.maximum(np.linalg.norm(truth.reshape(b, nt, -1), axis=-1), 1e-12)
    return diff / den


def predict_grid_2d(model: TimeFNO2d, w0_norm: torch.Tensor, w0_phys: torch.Tensor, times_t: torch.Tensor, scale: float, hard_ic: bool, tau: float) -> torch.Tensor:
    b, nx, ny = w0_norm.shape
    nt = times_t.numel()
    out = predict_field_2d(
        model,
        w0_norm.repeat_interleave(nt, dim=0),
        w0_phys.repeat_interleave(nt, dim=0),
        times_t.repeat(b),
        scale=scale,
        hard_ic=hard_ic,
        tau=tau,
    )
    return out.reshape(b, nt, nx, ny)


def train_2d_warm(c: dict, data: dict, context: dict, folder: Path, device: torch.device):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(config=c, context=context, environment=env_fingerprint(device))
    manifest = folder / "manifest.json"
    if manifest.exists() and read(manifest)["identity"] != identity:
        raise ValueError("2D warm identity mismatch")
    if (folder / "result.json").exists():
        res = read(folder / "result.json")
        if res["identity"] != identity or file_hash(folder / "checkpoints/final.pt") != res["final_sha256"]:
            raise ValueError("2D warm result mismatch")
        print("[skip]", folder, flush=True)
        return res

    raw_tr = data["train"]["x"]
    truth_tr = data["train"]["y"]
    obs_cols = c["observed_columns"]
    obs_truth = truth_tr[:, obs_cols]
    norm = dict(mean=float(raw_tr.mean()), std=float(raw_tr.std()))
    scale = float(obs_truth.std())

    x_norm = {
        s: torch.tensor((data[s]["x"] - norm["mean"]) / norm["std"], dtype=torch.float32, device=device)
        for s in ("train", "val")
    }
    x_phys = {
        s: torch.tensor(data[s]["x"], dtype=torch.float32, device=device)
        for s in ("train", "val")
    }
    obs_times = torch.tensor(np.array(TIMES)[obs_cols], dtype=torch.float32, device=device)
    all_times = torch.tensor(np.array(TIMES), dtype=torch.float32, device=device)
    obs_target = torch.tensor(obs_truth, dtype=torch.float32, device=device)

    # Per-snapshot inverse mean-square weighting with 5th percentile floor
    ms = np.mean(obs_truth ** 2, axis=(-2, -1))
    floor = float(np.quantile(ms, 0.05))
    w_np = 1.0 / np.maximum(ms, max(floor, 1e-12))
    w_np = w_np / w_np.mean()
    weights = torch.tensor(w_np[:, :, None, None], dtype=torch.float32, device=device)

    set_seed(c["seed"] + 8000)
    model = TimeFNO2d(c["width"], c["modes"], c["layers"]).to(device)
    initial = hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    rng = np.random.default_rng(c["seed"] + 8100)

    step, seconds, history = 0, 0.0, []
    bh = hashlib.sha256(b"").hexdigest()
    cp_path = folder / "checkpoints/latest.pt"
    if cp_path.exists():
        cp = torch.load(cp_path, map_location="cpu", weights_only=False)
        if cp["identity"] != identity:
            raise ValueError("2D warm checkpoint mismatch")
        model.load_state_dict(cp["model"])
        optimizer.load_state_dict(cp["optimizer"])
        restore_random(cp["rng"], rng)
        step, seconds, history, bh = cp["step"], cp["seconds"], cp["history"], cp["batch_hash"]

    atomic_json(manifest, dict(identity=identity, status="running", git_commit=git_commit()))
    hard_ic = bool(c["hard_ic"])
    tau = float(c["tau"])
    eval_cols = c["evaluation_columns"]

    def evaluate():
        model.eval()
        scores = {}
        with torch.no_grad():
            for split in ("train", "val"):
                preds = []
                for bn, bp in zip(x_norm[split].split(12), x_phys[split].split(12)):
                    preds.append(predict_grid_2d(model, bn, bp, all_times, scale, hard_ic, tau))
                pred_np = torch.cat(preds, dim=0).cpu().numpy().astype(np.float64)
                e = rel_l2_2d(pred_np, data[split]["y"])
                scores[split] = dict(primary=float(e[:, eval_cols].mean()), initial=float(e[:, 0].mean()))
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
        pred_obs = predict_grid_2d(model, x_norm["train"][idx], x_phys["train"][idx], obs_times, scale, hard_ic, tau)
        loss = (weights[idx] * ((pred_obs - obs_target[idx]) / scale).square()).mean()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite 2D warm loss")
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds += time.perf_counter() - t0
        step += 1
        if step % c["eval_every"] == 0 or step == c["steps"]:
            history.append(evaluate())
            event(folder, "evaluation", **history[-1])
            print(folder.name, "warm2d", step, history[-1]["metrics"]["val"]["primary"], flush=True)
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


def train_2d_continuation(c: dict, data: dict, context: dict, warm_path: Path, folder: Path, device: torch.device):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(config=c, context=context, warm_sha256=file_hash(warm_path), environment=env_fingerprint(device))
    manifest = folder / "manifest.json"
    if manifest.exists() and read(manifest)["identity"] != identity:
        raise ValueError("2D continuation identity mismatch")
    if (folder / "result.json").exists():
        res = read(folder / "result.json")
        if res["identity"] != identity or file_hash(folder / "checkpoints/final.pt") != res["final_sha256"]:
            raise ValueError("2D continuation result mismatch")
        print("[skip]", folder.name, flush=True)
        return res

    warm = torch.load(warm_path, map_location="cpu", weights_only=False)
    norm, scale = warm["normalization"], float(warm["scale"])
    raw_tr = data["train"]["x"]
    truth_tr = data["train"]["y"]
    obs_cols = c["observed_columns"]
    obs_truth = truth_tr[:, obs_cols]

    x_norm = {
        s: torch.tensor((data[s]["x"] - norm["mean"]) / norm["std"], dtype=torch.float32, device=device)
        for s in ("train", "val")
    }
    x_phys = {
        s: torch.tensor(data[s]["x"], dtype=torch.float32, device=device)
        for s in ("train", "val")
    }
    obs_times = torch.tensor(np.array(TIMES)[obs_cols], dtype=torch.float32, device=device)
    all_times = torch.tensor(np.array(TIMES), dtype=torch.float32, device=device)
    obs_target = torch.tensor(obs_truth, dtype=torch.float32, device=device)
    forcing_f = torch.fft.fft2(
        torch.tensor(kolmogorov_forcing(c["nx"], 1.0, c["forcing_amplitude"]), dtype=torch.float32, device=device),
        norm="forward",
    )

    ms = np.mean(obs_truth ** 2, axis=(-2, -1))
    floor = float(np.quantile(ms, 0.05))
    w_np = 1.0 / np.maximum(ms, max(floor, 1e-12))
    w_np = w_np / w_np.mean()
    weights = torch.tensor(w_np[:, :, None, None], dtype=torch.float32, device=device)

    set_seed(c["seed"] + 8000)
    model = TimeFNO2d(c["width"], c["modes"], c["layers"]).to(device)
    model.load_state_dict(warm["model"])
    initial = hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    optimizer.load_state_dict(warm["optimizer"])
    rng = np.random.default_rng()
    restore_random(warm["rng"], rng)
    crng = np.random.default_rng(c["seed"] + 8200)

    hard_ic = bool(c["hard_ic"])
    tau = float(c["tau"])
    probe = np.arange(min(12, len(raw_tr)))
    pt = torch.linspace(0.1, 0.9, len(probe), device=device)
    pred_p = predict_grid_2d(model, x_norm["train"][probe], x_phys["train"][probe], obs_times, scale, hard_ic, tau)
    data_p = (weights[probe] * ((pred_p - obs_target[probe]) / scale).square()).mean()
    pens_p = vorticity_penalties_2d(model, x_norm["train"][probe], x_phys["train"][probe], pt, forcing_f, scale, c)
    g_data = grad_norm(data_p, model)
    p_norms = {k: grad_norm(v, model) for k, v in pens_p.items()}
    unit_weights = {k: g_data / max(v, 1e-12) for k, v in p_norms.items()}
    calibration = dict(data_gradient_norm=g_data, penalty_gradient_norms=p_norms, unit_weights=unit_weights)
    del data_p, pens_p, pred_p

    active_terms = c["active_terms"]
    mults = {k: float(rho) * unit_weights[k] for k, rho in active_terms.items() if rho > 0.0}

    step, seconds, history = 0, 0.0, []
    bh = warm["batch_hash"]
    ch = hashlib.sha256(b"").hexdigest()
    cp_path = folder / "checkpoints/latest.pt"
    if cp_path.exists():
        cp = torch.load(cp_path, map_location="cpu", weights_only=False)
        if cp["identity"] != identity:
            raise ValueError("2D continuation checkpoint mismatch")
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
                preds = []
                for bn, bp in zip(x_norm[split].split(12), x_phys[split].split(12)):
                    preds.append(predict_grid_2d(model, bn, bp, all_times, scale, hard_ic, tau))
                pred_np = torch.cat(preds, dim=0).cpu().numpy().astype(np.float64)
                e = rel_l2_2d(pred_np, data[split]["y"])
                scores[split] = dict(primary=float(e[:, eval_cols].mean()), initial=float(e[:, 0].mean()))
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
        qt = crng.uniform(0.05, 0.95, len(idx)).astype("<f4")
        bh = hashlib.sha256(bytes.fromhex(bh) + idx.astype("<i8").tobytes()).hexdigest()
        ch = hashlib.sha256(bytes.fromhex(ch) + qt.tobytes()).hexdigest()

        optimizer.param_groups[0]["lr"] = learning_rate(c, step)
        optimizer.zero_grad(set_to_none=True)
        pred_obs = predict_grid_2d(model, x_norm["train"][idx], x_phys["train"][idx], obs_times, scale, hard_ic, tau)
        dl = (weights[idx] * ((pred_obs - obs_target[idx]) / scale).square()).mean()

        if mults:
            pens = vorticity_penalties_2d(
                model, x_norm["train"][idx], x_phys["train"][idx], torch.tensor(qt, device=device), forcing_f, scale, c
            )
            if ema_every > 0 and step > 0 and (step % ema_every == 0):
                gd_now = grad_norm(dl, model)
                for k in list(mults.keys()):
                    gp_now = grad_norm(pens[k], model)
                    mults[k] = ema_multiplier_update(
                        mults[k], gd_now, gp_now, float(active_terms[k]), unit_weights[k], ema_decay=0.8
                    )
            loss = dl + sum(mults[k] * pens[k] for k in mults)
        else:
            loss = dl

        if not torch.isfinite(loss):
            raise ValueError("nonfinite 2D continuation loss")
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


def score_2d_test_predictions(pred: np.ndarray, truth: np.ndarray, eval_cols: list[int]):
    """Compute vorticity RelL2, reconstructed velocity RelL2, vorticity-gradient RelL2,
    radial kinetic energy spectrum log10-MAE (all shells 1..24 and high shells 9..24), and enstrophy MAE.
    """
    b, nt, nx, ny = truth.shape
    w_err = rel_l2_2d(pred, truth)

    # Velocity RelL2 on interior times
    up, vp = vorticity_to_velocity_np(pred[:, eval_cols])
    ut, vt = vorticity_to_velocity_np(truth[:, eval_cols])
    vel_diff = np.sqrt(np.sum((up - ut) ** 2 + (vp - vt) ** 2, axis=(-2, -1)))
    vel_den = np.maximum(np.sqrt(np.sum(ut ** 2 + vt ** 2, axis=(-2, -1))), 1e-12)
    vel_rel = float((vel_diff / vel_den).mean())

    # Vorticity spatial gradient RelL2 on interior times
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=1.0 / nx)[:, None]
    ky = 2.0 * np.pi * np.fft.rfftfreq(ny, d=1.0 / ny)[None, :]
    k_mag = np.sqrt(kx * kx + ky * ky)
    pf = np.fft.rfft2(pred[:, eval_cols], axes=(-2, -1), norm="forward")
    tf = np.fft.rfft2(truth[:, eval_cols], axes=(-2, -1), norm="forward")
    w_rfft = np.full(ny // 2 + 1, 2.0)
    w_rfft[0] = 1.0
    w_rfft[-1] = 1.0
    grad_diff_sq = np.sum((np.abs(pf - tf) * k_mag) ** 2 * w_rfft, axis=(-2, -1))
    grad_true_sq = np.maximum(np.sum((np.abs(tf) * k_mag) ** 2 * w_rfft, axis=(-2, -1)), 1e-12)
    grad_rel = float(np.sqrt(grad_diff_sq / grad_true_sq).mean())

    # Radial kinetic energy spectrum log10-MAE (k = 1..24, resolved 1..8, unresolved/high 9..24)
    spec_p = radial_kinetic_energy_spectrum_np(pred[:, eval_cols], k_max=24)
    spec_t = radial_kinetic_energy_spectrum_np(truth[:, eval_cols], k_max=24)
    log_diff = np.abs(np.log10(spec_p + 1e-14) - np.log10(spec_t + 1e-14))
    spec_log_mae_all = float(log_diff.mean())
    spec_log_mae_high = float(log_diff[..., 8:].mean())  # k = 9..24

    # Enstrophy MAE across all 5 times and interior 3 times
    ens_p = enstrophy_np(pred)
    ens_t = enstrophy_np(truth)
    ens_mae_5 = float(np.abs(ens_p - ens_t).mean())
    ens_mae_interior = float(np.abs(ens_p[:, eval_cols] - ens_t[:, eval_cols]).mean())

    return dict(
        interior_vorticity_rel_l2=float(w_err[:, eval_cols].mean()),
        per_case_vorticity=w_err[:, eval_cols].mean(axis=1).tolist(),
        per_case_spec_high=log_diff[..., 8:].mean(axis=(-2, -1)).tolist(),
        interior_velocity_rel_l2=vel_rel,
        interior_gradient_rel_l2=grad_rel,
        spectrum_log10_mae_k1_24=spec_log_mae_all,
        spectrum_log10_mae_high_k9_24=spec_log_mae_high,
        enstrophy_mae_5times=ens_mae_5,
        enstrophy_mae_interior=ens_mae_interior,
        initial_t0_rel_l2=float(w_err[:, 0].mean()),
        final_t1_rel_l2=float(w_err[:, -1].mean()),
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
            raise ValueError(f"Sealed 2D source changed: {name}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = run_solver_qa_and_prepare_data(plan)
    data_hashes = {k: datasets[k]["sha256"] for k in ("train", "val")}
    plan_digest = digest(plan)

    base_cfg = dict(
        nx=plan["target_nx"],
        width=plan["width"],
        modes=plan["modes"],
        layers=plan["layers"],
        resolved_max_mode=plan["resolved_max_mode"],
        diffusion=plan["diffusion"],
        forcing_amplitude=plan["forcing_amplitude"],
        length=1.0,
        time_upper=1.0,
        tau=1.0,
        batch_size=plan["batch_size"],
        weight_decay=plan["weight_decay"],
        lr_min=plan["lr_min"],
        eval_every=plan["eval_every"],
        checkpoint_every=plan["checkpoint_every"],
        observed_columns=plan["observed_columns"],
        evaluation_columns=plan["evaluation_columns"],
    )

    # Train soft-IC and hard-IC warm starts per seed, then fork continuations
    for hard_ic_flag, warm_tag in [(False, "warm_soft"), (True, "warm_hard")]:
        for seed in plan["seeds"]:
            w_cfg = dict(base_cfg, seed=seed, hard_ic=hard_ic_flag, steps=plan["warm_steps"], lr=plan["warm_lr"])
            train_2d_warm(
                w_cfg, datasets, dict(plan=plan_digest, data=data_hashes, warm_tag=warm_tag),
                OUT / f"{warm_tag}_s{seed}", device,
            )

    for arm_name, arm_spec in plan["arms"].items():
        warm_tag = "warm_hard" if arm_spec["hard_ic"] else "warm_soft"
        for seed in plan["seeds"]:
            c_cfg = dict(
                base_cfg,
                seed=seed,
                arm=arm_name,
                hard_ic=arm_spec["hard_ic"],
                active_terms=arm_spec["active_terms"],
                ema_every=arm_spec["ema_every"],
                steps=plan["continuation_steps"],
                lr=plan["cont_lr"],
            )
            warm_cp = OUT / f"{warm_tag}_s{seed}/checkpoints/latest.pt"
            train_2d_continuation(
                c_cfg, datasets, dict(plan=plan_digest, data=data_hashes, warm_tag=warm_tag),
                warm_cp, OUT / f"{arm_name}_s{seed}", device,
            )

    # Score all 15 frozen final models on the 100 fresh confirmation trajectories (530000..530099)
    test_x = datasets["test"]["x"]
    test_y = datasets["test"]["y"]
    all_times_t = torch.tensor(np.array(TIMES), dtype=torch.float32, device=device)

    arm_summaries = {}
    case_vorticity = {}
    case_spec_high = {}

    for arm_name, arm_spec in plan["arms"].items():
        seed_rows = []
        for seed in plan["seeds"]:
            cp = torch.load(OUT / f"{arm_name}_s{seed}/checkpoints/final.pt", map_location="cpu", weights_only=False)
            model = TimeFNO2d(plan["width"], plan["modes"], plan["layers"]).to(device)
            model.load_state_dict(cp["model"])
            model.eval()
            norm, scale = cp["normalization"], float(cp["scale"])
            xn = torch.tensor((test_x - norm["mean"]) / norm["std"], dtype=torch.float32, device=device)
            xp = torch.tensor(test_x, dtype=torch.float32, device=device)
            preds = []
            with torch.no_grad():
                for bn, bp in zip(xn.split(12), xp.split(12)):
                    preds.append(predict_grid_2d(model, bn, bp, all_times_t, scale, arm_spec["hard_ic"], 1.0))
            pred_np = torch.cat(preds, dim=0).cpu().numpy().astype(np.float64)
            m = score_2d_test_predictions(pred_np, test_y, plan["evaluation_columns"])
            seed_rows.append(m)

        case_vorticity[arm_name] = np.mean([r["per_case_vorticity"] for r in seed_rows], axis=0)
        case_spec_high[arm_name] = np.mean([r["per_case_spec_high"] for r in seed_rows], axis=0)
        keys = [
            "interior_vorticity_rel_l2", "interior_velocity_rel_l2", "interior_gradient_rel_l2",
            "spectrum_log10_mae_k1_24", "spectrum_log10_mae_high_k9_24",
            "enstrophy_mae_5times", "enstrophy_mae_interior", "initial_t0_rel_l2", "final_t1_rel_l2",
        ]
        arm_summaries[arm_name] = {
            k: float(np.mean([r[k] for r in seed_rows])) for k in keys
        }
        arm_summaries[arm_name]["per_seed_vorticity"] = [float(r["interior_vorticity_rel_l2"]) for r in seed_rows]

    contrasts = {}
    for offset, (cname, left, right) in enumerate(plan["primary_contrasts"]):
        dv = case_vorticity[left] - case_vorticity[right]
        ds = case_spec_high[left] - case_spec_high[right]
        contrasts[cname] = dict(
            vorticity_difference=float(dv.mean()),
            vorticity_relative_gain=float(-dv.mean() / case_vorticity[right].mean()),
            vorticity_ci95=bootstrap_ci(dv, plan["bootstrap_seed"] + offset),
            high_spectrum_log10_difference=float(ds.mean()),
            high_spectrum_ci95=bootstrap_ci(ds, plan["bootstrap_seed"] + 100 + offset),
        )

    summary = dict(
        plan_sha256=file_hash(OUT / "plan.json"),
        solver_qa=read(OUT / "solver_qa.json"),
        data_sha256={k: datasets[k]["sha256"] for k in ("train", "val", "test")},
        confirmation_trajectories=len(test_x),
        arms=arm_summaries,
        contrasts=contrasts,
        confirmation_consumed=True,
    )
    atomic_json(OUT / "summary.json", summary)
    print("STAGE B 2D SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "qa", "run"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "training.lock"), timeout=0):
        p = make_plan()
        locked_json(OUT / "plan.json", p)
        if args.stage == "qa":
            run_solver_qa_and_prepare_data(p)
        elif args.stage == "run":
            run(p)
