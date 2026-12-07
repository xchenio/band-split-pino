"""Portable git-commit lock verification helper."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def committed(path: Path) -> None:
    rel = path.relative_to(ROOT).as_posix()
    data = subprocess.check_output(["git", "show", "HEAD:" + rel], cwd=ROOT)
    if json.loads(data) != json.loads(path.read_text(encoding="utf-8")):
        raise ValueError("lock not committed unchanged: " + str(path))
