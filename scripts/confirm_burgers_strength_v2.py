"""Seal, score and replay the fixed Burgers strength comparisons on new trajectory IDs."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_burgers_strength_extension import read_json, require
from scripts.physics_token_core import trajectory_errors
from scripts.run_incremental_modal import committed
from scripts.run_public_ridge_residual import digest, locked_json
from scripts.time_fno_baseline import predict
from src.public_benchmark import atomic_json, file_hash
from src.resume import atomic_save
from src.time_fno import TimeFNO1d

RESULTS = ROOT / "results"
OUT = RESULTS / "burgers_strength_confirmation_v2"
PREVIOUS = RESULTS / "fno_regularization_confirmation_v1"
EXTENSION = RESULTS / "burgers_strength_extension_v1"
CACHE = ROOT / "external_data" / OUT.name
ARMS = ("physics_r3", "curvature_r1", "physics_r0.3", "curvature_r0.3")
SOURCES = (Path(__file__), ROOT / "src/time_fno.py", ROOT / "src/fno.py",
           ROOT / "scripts/time_fno_baseline.py", ROOT / "scripts/physics_token_core.py",
           ROOT / "docs/BURGERS_STRENGTH_CONFIRMATION_V2.md")


def rel(path):
    return path.relative_to(ROOT).as_posix()


def id_metadata(name):
    return any(word in name for word in ("plan", "split", "protocol", "_opened", "historical_id_audit"))


def recorded_ids(obj):
    ids = set()
    def visit(value, key):
        if isinstance(value, dict):
            for k, v in value.items():
                visit(v, k)
        elif isinstance(value, list):
            if key.endswith("_ids") or key in ("ids", "train", "val", "test", "burgers", "reserved",
                                               "reserved_confirmation", "correction_rows", "representation_rows"):
                ids.update(i for i in value if type(i) is int and 0 <= i < 10000)
            for item in value:
                if isinstance(item, (list, dict)):
                    visit(item, key)
    visit(obj, "")
    return ids


def registry(commit):
    """Use only split metadata, including previous revisions and the public S1 cohort."""
    paths = [p for p in RESULTS.rglob("*.json") if OUT not in p.parents and id_metadata(p.name)]
    paths.extend((ROOT / "external_data").rglob("protocol.json"))
    used = set(range(128))
    artifacts = {}
    for path in sorted(paths):
        used.update(recorded_ids(read_json(path)))
        artifacts[rel(path)] = file_hash(path)
    # Some diagnostics and confirmation receipts store sample IDs outside a plan.
    # Scan the tracked tree at the audit revision so parallel work cannot alter the inventory.
    extra_records = {}
    names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", commit, "results"],
                                    cwd=ROOT, encoding="utf8")
    for name in names.splitlines():
        if not name.endswith(".json") or name in artifacts:
            continue
        case_ids = recorded_ids(read_json(ROOT / name))
        if case_ids:
            used.update(case_ids)
            extra_records[name] = file_hash(ROOT / name)
    artifacts.update(extra_records)
    blobs = {}
    git_objects = subprocess.check_output(["git", "rev-list", "--objects", commit], cwd=ROOT, encoding="utf8")
    for line in git_objects.splitlines():
        sha, _, name = line.partition(" ")
        if name.startswith("results/") and name.endswith(".json") and id_metadata(Path(name).name):
            obj = subprocess.check_output(["git", "cat-file", "blob", sha], cwd=ROOT)
            used.update(recorded_ids(json.loads(obj)))
            blobs[sha] = name
    supplemental = ROOT / "output/matcom_upload/Burgers_strength_data.zip"
    with ZipFile(supplemental) as archive:
        with archive.open("per_trajectory_development.csv") as data:
            s1_ids = {int(row["trajectory_id"]) for row in csv.DictReader(io.TextIOWrapper(data, encoding="utf8"))}
    require(s1_ids == set(read_json(EXTENSION / "plan.json")["val_ids"]), "S1 cohort mismatch")
    used.update(s1_ids)
    artifacts[rel(supplemental)] = file_hash(supplemental)
    return dict(prior_commit=commit, artifacts=artifacts, historical_git_blobs=blobs,
                excluded_ids=sorted(used), available=10000 - len(used), s1_development_cases=len(s1_ids),
                extra_tracked_id_records=len(extra_records))


def lock():
    if (OUT / "plan.json").exists():
        committed(OUT / "plan.json")
        print("Existing committed seal retained.")
        return
    before = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, encoding="ascii").strip()
    history = registry(before)
    available = sorted(set(range(10000)) - set(history["excluded_ids"]))
    require(len(available) >= 1000, "less than 1000 available cases: revisit design before reading labels")
    ids = np.random.default_rng(2026120301).permutation(available)[:1000].tolist()
    old = read_json(PREVIOUS / "plan.json")
    new_audit = read_json(EXTENSION / "checkpoint_audit.json")
    require(new_audit["completed_runs"] == 18 and not new_audit["holdout_scored"], "development audit")
    models = {}
    for arm in ARMS:
        original = arm.endswith("r0.3")
        family = arm.split("_")[0]
        for seed in range(3):
            key = f"{arm}_s{seed}"
            folder = (RESULTS / "fno_regularization_v1" if original else EXTENSION) / key
            record = read_json(folder / "result.json")
            committed(folder / "result.json")
            cp = folder / "checkpoints/final.pt"
            sha = file_hash(cp)
            require(sha == record["final_sha256"], key)
            if original:
                require(sha == old["models"][family][seed]["sha256"], "old holdout checkpoint")
            else:
                require(any(r["run"] == key and r["final_sha256"] == sha for r in new_audit["evidence"]),
                        "extension checkpoint")
            models[key] = dict(arm=arm, seed=seed, path=rel(cp), sha256=sha,
                               result_sha256=file_hash(folder / "result.json"))
    locked_json(OUT / "registry.json", history)
    plan = dict(version=2, prior_commit=before, registry_sha256=file_hash(OUT / "registry.json"),
                source={rel(p): file_hash(p) for p in SOURCES}, dataset_sha256=old["dataset_sha256"],
                source_file=rel(Path(old["dataset_source"])), time_indices=old["time_indices"], times=old["times"],
                confirmation_ids=ids, sample_seed=2026120301, bootstrap_seed=2026120302,
                replicates=10000, primary="physics_r3 minus curvature_r1, absolute difference in relative field error",
                models=models, original_confirmation_plan_sha256=file_hash(PREVIOUS / "plan.json"),
                development_audit_sha256=file_hash(EXTENSION / "checkpoint_audit.json"))
    locked_json(OUT / "plan.json", plan)
    print("Eligible:", len(available), "Selected:", len(ids), "Models:", len(models), flush=True)


def selected_data(plan, audit):
    """Checkpoint input extraction in ten independent chunks. Audit directly rereads the HDF5."""
    path = ROOT / plan["source_file"]
    require(file_hash(path) == plan["dataset_sha256"], "Burgers source checksum changed")
    ids = plan["confirmation_ids"]
    arrays = []
    with h5py.File(path, "r") as source:
        require(source["tensor"].shape == (10000, 201, 1024), "unexpected field shape")
        np.testing.assert_allclose(source["t-coordinate"][plan["time_indices"]], plan["times"], atol=1e-7)
        grid = source["x-coordinate"][::4]
        for start in range(0, len(ids), 100):
            batch_ids = ids[start:start + 100]
            cache = CACHE / f"rows_{start:04d}.pt"
            if cache.exists() and not audit:
                block = torch.load(cache, map_location="cpu", weights_only=False)
                values = block["values"]
                require(block["ids"] == batch_ids and block["plan"] == digest(plan)
                        and block["sha256"] == hashlib.sha256(values.tobytes()).hexdigest(), "cache identity")
            else:
                values = np.stack([source["tensor"][i, plan["time_indices"], ::4] for i in batch_ids])
                require(np.isfinite(values).all(), "nonfinite reference values")
                if not audit:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    atomic_save(dict(ids=batch_ids, plan=digest(plan), values=values,
                                     sha256=hashlib.sha256(values.tobytes()).hexdigest()), cache)
            arrays.append(values)
    return np.concatenate(arrays), grid


def field_errors(checkpoint, reference, grid, times, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    c = state["identity"]["config"]
    model = TimeFNO1d(c["width"], c["modes"], c["layers"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    norm = state["normalization"]
    initial = reference[:, 0].astype(float)
    inputs = torch.tensor((initial - norm["mean"]) / norm["std"], dtype=torch.float32, device=device)
    coords = torch.tensor(grid, dtype=torch.float32, device=device)
    nodes = torch.tensor(times, dtype=torch.float32, device=device)
    with torch.no_grad():
        pred = torch.cat([predict(model, b, nodes, coords) for b in inputs.split(16)]).cpu().numpy()
    physical = pred.astype(float) * state["scale"] + initial.mean(1)[:, None, None]
    return trajectory_errors(physical, reference)


def summarize(plan, rows):
    scores = {arm: np.array([rows[f"{arm}_s{seed}"]["per_sample"] for seed in range(3)]) for arm in ARMS}
    expanded = scores["physics_r3"] - scores["curvature_r1"]
    old = scores["physics_r0.3"] - scores["curvature_r0.3"]
    effects = {}
    for name, matrix in (("expanded", expanded), ("original", old), ("expanded_minus_original", expanded - old)):
        effects[name] = dict(mean=float(matrix.mean()), per_seed=matrix.mean(1).tolist())
    # Use identical paired trajectory draws for the absolute and relative primary effects.
    delta = expanded.mean(0)
    baseline = scores["curvature_r1"].mean(0)
    rng = np.random.default_rng(plan["bootstrap_seed"])
    draws = np.empty((plan["replicates"], 2))
    for lo in range(0, len(draws), 100):
        block = draws[lo:lo + 100]
        idx = rng.integers(len(delta), size=(len(block), len(delta)))
        block[:, 0] = delta[idx].mean(1)
        block[:, 1] = block[:, 0] / baseline[idx].mean(1)
    effects["expanded"].update(interval95=np.quantile(draws[:, 0], [.025, .975]).tolist(),
                             relative_difference=float(delta.mean() / baseline.mean()),
                             relative_interval95=np.quantile(draws[:, 1], [.025, .975]).tolist())
    return dict(plan=digest(plan), trajectories=len(delta), models=len(rows),
                arms={arm: dict(mean=float(a.mean()), per_seed=a.mean(1).tolist()) for arm, a in scores.items()},
                contrasts=effects)


def evaluate(audit=False):
    committed(OUT / "plan.json")
    committed(OUT / "registry.json")
    plan = read_json(OUT / "plan.json")
    require(file_hash(OUT / "registry.json") == plan["registry_sha256"], "registry changed")
    h = read_json(OUT / "registry.json")
    ids = plan["confirmation_ids"]
    require(len(set(ids)) == len(ids) == 1000 and set(ids).isdisjoint(h["excluded_ids"]), "split overlap")
    for name, sha in {**h["artifacts"], **plan["source"]}.items():
        require(file_hash(ROOT / name) == sha, f"changed protocol evidence: {name}")
    for entry in plan["models"].values():
        require(file_hash(ROOT / entry["path"]) == entry["sha256"], "checkpoint hash changed")
    # Freeze consumption before any label read, even if extraction subsequently fails.
    locked_json(OUT / "opened.json", dict(plan=digest(plan), consumed=True, trajectories=len(ids)))
    values, grid = selected_data(plan, audit)
    device = torch.device("cpu" if audit else "cuda")
    rows = {}
    maximum = 0.
    for key, entry in plan["models"].items():
        path = OUT / "runs" / f"{key}.json"
        ident = {"plan": digest(plan), "weights": entry["sha256"]}
        if not path.exists() or audit:
            errs = field_errors(ROOT / entry["path"], values, grid, plan["times"], device)
            require(errs.shape == (len(ids), 5) and np.isfinite(errs).all(), key)
            row = dict(identity=ident, trajectory_ids=ids, per_sample=errs[:, 1:].mean(1).tolist(),
                       by_time=errs.mean(0).tolist())
            if audit:
                saved = read_json(path)
                for field in ("per_sample", "by_time"):
                    np.testing.assert_allclose(row[field], saved[field], rtol=1e-5, atol=1e-6)
                maximum = max(maximum, float(np.max(np.abs(np.array(row["per_sample"]) - saved["per_sample"]))))
            else:
                atomic_json(path, row)
        rows[key] = read_json(path)
        require(rows[key]["identity"] == ident and rows[key]["trajectory_ids"] == ids
                and len(rows[key]["per_sample"]) == len(ids), f"row identity: {key}")
        print(device, key, flush=True)
    summary = summarize(plan, rows)
    if audit:
        require(summary == read_json(OUT / "summary.json"), "summary replay mismatch")
        atomic_json(OUT / "audit.json", dict(plan=digest(plan), reread_hdf5=True, replays=len(rows),
                    device="cpu", max_absolute_per_sample_error_difference=maximum,
                    run_sha256={key:file_hash(OUT / "runs" / f"{key}.json") for key in rows}))
    else:
        locked_json(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "run", "audit"))
    stage = parser.parse_args().stage
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if stage == "seal":
        lock()
    else:
        evaluate(audit=stage == "audit")
