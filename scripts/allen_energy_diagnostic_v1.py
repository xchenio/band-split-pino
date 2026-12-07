"""Replay the frozen Allen–Cahn fields and evaluate their physical free energy."""
import csv
import os
from pathlib import Path
import sys

import numpy as np
from scipy.signal import fftconvolve, resample
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_allen_cahn_fresh_confirmation as frozen
from scripts.allen_cahn_data import initial
from scripts.allen_cahn_trajectory_v1 import trajectories
from src.public_benchmark import atomic_json, file_hash

OUT = ROOT / "results/allen_energy_diagnostic_v1"
PROTOCOL = ROOT / "docs/ALLEN_ENERGY_DIAGNOSTIC_V1.md"
LENGTH = 2.0
RISE_THRESHOLD = 1e-8
PLAN = "5929fb27b95a881f9d6f13be14109995c9534d48a91aa9c626c046d4facc47a4"
DATA = "50a7375941f2577f10abff9bd70996fd576ebbbcca0c9cb33fd29d5ec15abfed"


def energy(fields):
    """Periodic integral of the energy density of the real trigonometric interpolant."""
    fields = np.asarray(fields, dtype=np.float64)
    size = 4 * fields.shape[-1]
    fine = resample(fields, size, axis=-1)
    q = 2 * np.pi * np.fft.rfftfreq(size, d=LENGTH / size)
    grad = np.fft.irfft(1j * q * np.fft.rfft(fine, axis=-1), n=size, axis=-1)
    return LENGTH * np.mean(0.005 * grad**2 + 1.25 * (1 - fine**2)**2, axis=-1)


def coefficient_energy(fields):
    """Independent coefficient-space Parseval/convolution evaluation, without resampling."""
    n = fields.shape[-1]
    if n % 2:
        raise ValueError("The V2 grid uses even length")
    ordered = np.fft.fftshift(np.fft.fft(fields, axis=-1, norm="forward"), axes=-1)
    ordered[..., :1] *= 0.5
    coeff = np.concatenate((ordered, ordered[..., :1]), axis=-1)
    q = np.arange(-n // 2, n // 2 + 1) * (2 * np.pi / LENGTH)
    square_minus_one = fftconvolve(coeff, coeff, mode="full", axes=-1)
    square_minus_one[..., n] -= 1
    return LENGTH * (0.005 * (np.abs(q * coeff)**2).sum(axis=-1)
                     + 1.25 * (np.abs(square_minus_one)**2).sum(axis=-1))


def checked_energy(fields):
    values = energy(fields)
    alternate = coefficient_energy(fields)
    np.testing.assert_allclose(values, alternate, atol=1e-10, rtol=0, equal_nan=False)
    return values, float(np.abs(values - alternate).max())


def reference_qa():
    x = frozen.GRID
    np.testing.assert_allclose(checked_energy(np.ones_like(x))[0], 0, atol=1e-12)
    np.testing.assert_allclose(checked_energy(np.zeros_like(x))[0], 2.5, atol=1e-12)
    # For amplitude A, mean(cos²)=1/2 and mean(cos⁴)=3/8, including the Nyquist cosine.
    amplitude = 0.25
    for mode in (3, 128):
        q = mode * np.pi
        field = amplitude * np.cos(q * x)
        expected = LENGTH * (0.005 * (amplitude * q)**2 / 2
                             + 1.25 * (1 - amplitude**2 + 3 * amplitude**4 / 8))
        np.testing.assert_allclose(checked_energy(field)[0], expected, atol=1e-10, rtol=0)
    def solve_energy(n, dt):
        fields = trajectories(initial(frozen.QA_IDS, n), frozen.TIMES, dt=dt)
        return checked_energy(fields)[0]
    base = solve_energy(256, 0.0005)
    fine_time = solve_energy(256, 0.00025)
    fine_space = solve_energy(512, 0.00025)
    delta_t = float(np.max(np.abs(base - fine_time)))
    delta_x = float(np.max(np.abs(fine_time - fine_space)))
    if max(delta_t, delta_x) >= 1e-4:
        raise ValueError(f"Reference free energy failed refinement: {delta_t}, {delta_x}")
    return dict(ids=frozen.QA_IDS, max_time_refinement=delta_t, max_space_refinement=delta_x)


def predict(entry, x, prediction_digest, device):
    checkpoint = torch.load(ROOT / entry["checkpoint_path"], map_location="cpu", weights_only=False)
    if (frozen.model_hash(checkpoint["model"]) != entry["weights_sha256"]
            or checkpoint["normalization"] != entry["normalization"]
            or checkpoint["scale"] != entry["target_scale"]):
        raise ValueError("Archived model or normalization changed")
    config = entry["config"]
    model = frozen.PositionTimeFNO1d(config["width"], config["modes"], config["layers"],
                                     position=config["position"], length=config["length"],
                                     position_center=config["position_center"],
                                     position_scale=config["position_scale"]).to(device)
    model.load_state_dict(checkpoint["model"])
    fields = frozen._predict(model, x, checkpoint, device)
    if frozen.array_hash(fields) != prediction_digest:
        raise ValueError("Regenerated predictions differ from the V2 run")
    return fields


def summarize(ref, records, ids):
    tmp = OUT / "per_trajectory_energy.csv.tmp"
    groups = {}
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("condition", "arm", "seed", "trajectory_id", "time",
                         "reference_energy", "predicted_energy"))
        for condition in frozen.CONDITIONS:
            groups[condition] = {}
            for arm in frozen.ARMS:
                values = np.array([records[f"{condition}/{arm}_s{s}"]["energy"] for s in frozen.SEEDS])
                absolute = np.abs(values - ref)
                rises = np.diff(values, axis=-1) > RISE_THRESHOLD
                groups[condition][arm] = dict(
                    mean_absolute=float(absolute.mean()), by_seed=absolute.mean(axis=(1, 2)).tolist(),
                    by_time=absolute.mean(axis=(0, 1)).tolist(),
                    rise_count=int(rises.sum()), interval_count=rises.size,
                    rises_by_seed=rises.sum(axis=(1, 2)).tolist(),
                    rises_by_interval=rises.sum(axis=(0, 1)).tolist())
                for seed in frozen.SEEDS:
                    for case, case_id in enumerate(ids):
                        for t, time in enumerate(frozen.TIMES):
                            writer.writerow((condition, arm, seed, int(case_id), time,
                                             ref[case, t], values[seed, case, t]))
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(OUT / "per_trajectory_energy.csv")
    return groups


def run():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plan = frozen.read_json(frozen.OUT / "plan.json")
    frozen.verify_plan(plan)
    source_data = frozen.OUT / "confirmation_data.npz"
    if frozen.digest(plan) != PLAN or file_hash(source_data) != DATA:
        raise ValueError("Unexpected frozen evaluation inputs")
    with np.load(source_data, allow_pickle=False) as data:
        x, truth, ids = data["x"], data["y"], data["ids"]
        np.testing.assert_array_equal(data["times"], frozen.TIMES)
        np.testing.assert_array_equal(data["grid"], frozen.GRID)
        np.testing.assert_array_equal(ids, frozen.CONFIRM_IDS)
    qa = reference_qa()
    ref, mismatch = checked_energy(truth)
    ref_delta = np.diff(ref, axis=-1)
    qa.update(reference_max_spectral_check=mismatch, reference_rises=int((ref_delta > RISE_THRESHOLD).sum()),
              reference_interval_count=ref_delta.size, largest_reference_increment=float(ref_delta.max()))
    identity = dict(plan=PLAN, data=DATA, protocol=file_hash(PROTOCOL), code=file_hash(__file__))
    records = {}
    for key, entry in plan["models"].items():
        filename = key.replace("/", "__").replace("_s", "__s") + ".json"
        archived = frozen.read_json(frozen.OUT / "runs" / filename)
        if archived["model_key"] != key or archived["trajectory_ids"] != ids.tolist():
            raise ValueError(f"Frozen case identity mismatch: {key}")
        expected = dict(**identity, weights=entry["weights_sha256"],
                        predictions=archived["prediction_sha256"], model=key)
        checkpoint = OUT / "runs" / filename
        if checkpoint.exists():
            row = frozen.read_json(checkpoint)
        else:
            fields = predict(entry, x, expected["predictions"], device)
            energies, diff = checked_energy(fields)
            payload = energies.tolist()
            row = dict(identity=expected, energy=payload, energy_digest=frozen.digest(payload),
                       max_spectral_check=diff)
            atomic_json(checkpoint, row)
        if (row["identity"] != expected or row["energy_digest"] != frozen.digest(row["energy"])
                or np.shape(row["energy"]) != ref.shape):
            raise ValueError(f"Interrupted-run checkpoint failed verification: {key}")
        records[key] = row
        print(f"{len(records):2d}/24 {key}", flush=True)
    groups = summarize(ref, records, ids)
    qa["model_max_spectral_check"] = max(row["max_spectral_check"] for row in records.values())
    result = dict(identity=identity, time=frozen.TIMES.tolist(), ids=ids.tolist(),
                  rise_threshold=RISE_THRESHOLD, reference_mean_by_time=ref.mean(axis=0).tolist(),
                  numerical_checks=qa, groups=groups,
                  csv_sha256=file_hash(OUT / "per_trajectory_energy.csv"))
    atomic_json(OUT / "summary.json", result)


if __name__ == "__main__":
    run()
