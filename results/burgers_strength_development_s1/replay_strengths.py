"""Run with Python 3.9+ in the extracted Supplementary Data S1 directory."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

root = Path(__file__).resolve().parent
families = ("physics", "gradient", "curvature")
strengths = (0.03, 0.1, 0.3, 1.0, 3.0)
groups = defaultdict(dict)
with (root / "per_trajectory_development.csv").open(encoding="utf-8", newline="") as source:
    for row in csv.DictReader(source):
        key = (row["family"], float(row["rho"]), int(row["seed"]))
        case = int(row["trajectory_id"])
        value = float(row["mean_relative_field_error"])
        if case in groups[key] or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid score for {key}, trajectory {case}")
        groups[key][case] = value

expected = [(name, rho) for name in families for rho in strengths] + [("none", 0.0)]
if set(groups) != {(name, rho, seed) for name, rho in expected for seed in range(3)}:
    raise ValueError("Missing or unexpected fits")
cases = groups["none", 0.0, 0].keys()
if len(cases) != 200 or any(data.keys() != cases for data in groups.values()):
    raise ValueError("The fits must use the same 200 development trajectories")

with (root / "burgers_strength_development.csv").open(encoding="utf-8", newline="") as source:
    rows = list(csv.DictReader(source))
if len(rows) != len(expected) or {(r["family"], float(r["rho"])) for r in rows} != set(expected):
    raise ValueError("Aggregate table has unexpected rows")
means = {}
for row in rows:
    name, rho = row["family"], float(row["rho"])
    scores = [fmean(groups[name, rho, seed].values()) for seed in range(3)]
    for seed, score in enumerate(scores):
        if not math.isclose(score, float(row[f"seed_{seed}"]), rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Mismatch for {name}, rho={rho}, seed={seed}")
    means[name, rho] = fmean(scores)
    if not math.isclose(means[name, rho], float(row["mean"]), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Aggregate mismatch for {name}, rho={rho}")

for label, grid in (("Original grid", strengths[:3]), ("Expanded grid", strengths)):
    print(label)
    selected = {}
    for name in families:
        best = min(grid, key=lambda rho: (means[name, rho], rho))
        selected[name] = best
        print(f"  {name:10} rho={best:g}    mean relative field error={means[name, best]:.9f}")
    differences = []
    for seed in range(3):
        residual = groups["physics", selected["physics"], seed]
        curvature = groups["curvature", selected["curvature"], seed]
        differences.append(fmean(residual[i] - curvature[i] for i in cases))
    print("  residual minus curvature, seeds 0/1/2:",
          "  ".join(f"{value:+.9f}" for value in differences))
    print(f"  three-seed difference: {fmean(differences):+.9f}")
