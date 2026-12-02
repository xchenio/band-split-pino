"""Random seeds and runtime provenance for training."""
from pathlib import Path
import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def env_fingerprint(device) -> dict:
    """运行环境指纹：库版本 + GPU 型号。"""
    import platform
    out = {"python": platform.python_version(), "torch": torch.__version__,
           "numpy": np.__version__, "device": str(device)}
    if torch.cuda.is_available():
        try:
            out["gpu"] = torch.cuda.get_device_name(0)
            out["cuda"] = torch.version.cuda
        except Exception:                                # noqa: BLE001
            pass
    return out


def code_fingerprint(root, globs=("src/**/*.py", "scripts/**/*.py")) -> str:
    """Hash source paths and bytes for local retraining provenance."""
    import hashlib
    root = Path(root)
    h = hashlib.sha256()
    for g in globs:
        for p in sorted(root.glob(g)):
            h.update(str(p.relative_to(root)).encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:16]
