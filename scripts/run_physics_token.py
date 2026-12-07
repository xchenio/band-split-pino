"""Portable PDEBench 1D Burgers Nu=0.001 HDF5 loader with SHA-256 verification."""
from pathlib import Path
import h5py
import numpy as np
import torch
from scripts.training_utils import digest
from src.public_benchmark import file_hash

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "external_data/burgers_nu001"


def load_data(p: dict):
    DATA.mkdir(parents=True, exist_ok=True)
    cache_path = DATA / "development.pt"
    if cache_path.exists():
        obj = torch.load(cache_path, weights_only=False)
        if obj["plan"] != digest(p):
            raise ValueError("data cache mismatch")
        return obj["arrays"], dict(plan=digest(p), data_sha256=file_hash(cache_path))
    src_path = Path(p["dataset_source"])
    if not src_path.is_file() or file_hash(src_path) != p["dataset_sha256"]:
        raise ValueError("Supply PDEBench 1D_Burgers_Sols_Nu0.001.hdf5 matching dataset_sha256")
    with h5py.File(src_path, "r") as f:
        if f["tensor"].shape != (10000, 201, 1024) or abs(float(f.attrs["Nu"]) - 0.001) > 1e-12:
            raise ValueError("source physics/layout mismatch")
        np.testing.assert_allclose(f["t-coordinate"][p["time_indices"]], p["times"], atol=1e-7)
        arrays = dict(times=p["times"], grid256=f["x-coordinate"][::4], grid512=f["x-coordinate"][::2])
        for split, ids in (("train", p["train_ids"]), ("val", p["val_ids"])):
            values = np.stack([f["tensor"][int(i), p["time_indices"], :] for i in ids])
            arrays[split + "_x"] = values[:, 0, ::4].copy()
            arrays[split + "_y"] = values[:, :, ::4].copy()
            if split == "val":
                arrays["val_y512"] = values[:, :, ::2].copy()
    return arrays, dict(plan=digest(p), data_sha256=p["dataset_sha256"])
