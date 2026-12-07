"""Portable immutable JSON lock and provenance helpers."""
import json
from pathlib import Path
from scripts.training_utils import digest, event, git_commit
from src.public_benchmark import atomic_json

__all__ = ["digest", "event", "git_commit", "locked_json"]


def locked_json(path: Path, value) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError("immutable record mismatch: " + str(path))
    else:
        atomic_json(path, value)
