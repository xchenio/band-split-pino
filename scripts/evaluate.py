"""Score a newly trained model on the already-used study confirmation trajectories."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from scripts.time_fno_baseline import predict
from scripts.training_utils import trajectory_errors
from src.periodic_position_fno import PositionTimeFNO1d
from src.public_benchmark import EXPECTED_SHA256, atomic_json, file_hash
from src.time_fno import TimeFNO1d

ROOT = Path(__file__).resolve().parents[1]


def load_fields(study, source):
    if study == "allen":
        dataset = ROOT / "results/allen_cahn_fresh_confirmation_v2/confirmation_data.npz"
        with np.load(dataset, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], np.arange(320000, 320200))
            return {key: data[key].copy() for key in ("ids", "x", "y", "times", "grid")}
    folder = ROOT / "results/fno_regularization_confirmation_v1"
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    if not source.is_file() or file_hash(source) != EXPECTED_SHA256["1D_Burgers_Sols_Nu0.001.hdf5"]:
        raise ValueError("Supply the registered PDEBench Burgers HDF5 via --source")
    ids = np.asarray(plan["confirmation_ids"])
    if ids.shape != (500,) or len(np.unique(ids)) != len(ids):
        raise ValueError("Invalid Burgers confirmation IDs")
    with h5py.File(source, "r") as h:
        fields = np.stack([h["tensor"][int(i), plan["time_indices"], ::4] for i in ids])
        return dict(ids=ids, times=plan["times"], grid=h["x-coordinate"][::4],
                    x=fields[:, 0], y=fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="A final.pt produced by scripts.train.")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--source", type=Path, default=ROOT / "external_data/pdebench/1D_Burgers_Sols_Nu0.001.hdf5")
    parser.add_argument("--output", type=Path, required=True, help="New per-trajectory score file.")
    args = parser.parse_args()
    # The archived training engine stores the torch version in the checkpoint metadata.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        cp = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    ident = cp["identity"]
    c = ident["config"]
    study = ident["context"]["study"]
    if study not in ("allen", "burgers") or c.get("kind") in ("warm", None):
        parser.error("Supply a final continuation checkpoint from the Burgers or Allen interval/pointwise study.")
    if args.output.exists():
        parser.error("Choose a new output file.")
    torch.set_num_threads(4)
    data = load_fields(study, args.source)
    args3 = (c["width"], c["modes"], c["layers"])
    if study == "allen":
        model = PositionTimeFNO1d(*args3, position=c["position"], length=c["length"],
                                  position_center=c["position_center"], position_scale=c["position_scale"])
    else:
        model = TimeFNO1d(*args3)
    model.load_state_dict(cp["model"])
    model.to(args.device).eval()
    raw = np.asarray(data["x"], dtype=np.float64)
    norm = cp["normalization"]
    x = torch.tensor((raw - norm["mean"]) / norm["std"], dtype=torch.float32, device=args.device)
    times = torch.as_tensor(data["times"], dtype=torch.float32, device=args.device)
    grid = torch.as_tensor(data["grid"], dtype=torch.float32, device=args.device)
    with torch.no_grad():
        prediction = torch.cat([predict(model, chunk, times, grid) for chunk in x.split(16)])
    fields = prediction.cpu().numpy().astype(np.float64) * cp["scale"] + raw.mean(1)[:, None, None]
    error = trajectory_errors(fields, data["y"])
    columns = c.get("evaluation_columns", [1, 2, 3, 4])
    per_case = error[:, columns].mean(axis=1)
    atomic_json(args.output, dict(study=study, seed=c["seed"], arm=c["kind"], ids=data["ids"].tolist(),
                                  checkpoint_sha256=file_hash(args.checkpoint), columns=columns,
                                  mean_field_error=float(per_case.mean()), per_case=per_case.tolist(),
                                  by_time=error.mean(axis=0).tolist()))
    print("Mean relative field error", float(per_case.mean()))


if __name__ == "__main__":
    main()
