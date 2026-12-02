"""Shared loss, schedule, metrics and checkpoint provenance helpers."""
from datetime import datetime, timezone
import json
import hashlib
import math
import os
from pathlib import Path
import subprocess
import numpy as np


def git_commit():
    root = Path(__file__).resolve().parents[1]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def event(folder, name, **values):
    with (Path(folder)/'events.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(dict(event=name, utc=datetime.now(timezone.utc).isoformat(), **values))+'\n')
        f.flush()
        os.fsync(f.fileno())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def learning_rate(cfg, step):
    phase = step / max(cfg['steps'] - 1, 1)
    return cfg['lr_min'] + .5*(cfg['lr']-cfg['lr_min'])*(1+math.cos(math.pi*phase))


def trajectory_errors(pred,true):
    return np.linalg.norm(pred-true,axis=2)/np.maximum(np.linalg.norm(true,axis=2),1e-12)


def sample_weights(y, objective):
    energy = np.mean(np.asarray(y, dtype=np.float64)**2, axis=1)
    floor = max(float(np.quantile(energy, .05)), 1e-12)
    if objective == 'mse':
        return np.ones(len(y)), floor
    if objective != 'normalized':
        raise ValueError('unknown objective')
    weights = 1/np.maximum(energy, floor)
    return weights/weights.mean(), floor


def metrics(pred,true):
    pred,true=np.asarray(pred,dtype=np.float64),np.asarray(true,dtype=np.float64)
    residual=pred-true
    return dict(mean_relative_l2=float(np.mean(np.linalg.norm(residual,axis=1)/np.maximum(np.linalg.norm(true,axis=1),1e-12))),
                relative_fro=float(np.linalg.norm(residual)/max(np.linalg.norm(true),1e-12)),
                rmse=float(np.sqrt(np.mean(residual**2))))
