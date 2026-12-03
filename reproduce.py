"""Recompute field-error contrasts from archived trajectory scores on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(actual, archived):
    np.testing.assert_allclose(actual, archived, rtol=1e-10, atol=1e-13, equal_nan=False)


def bootstrap_interval(delta, seed, replicates, tail):
    """Resample whole trajectories after averaging fitted seeds within trajectory."""
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates)
    for start in range(0, replicates, 256):
        block = draws[start:start + 256]
        indices = rng.integers(len(delta), size=(block.size, len(delta)))
        block[:] = delta[indices].mean(axis=1)
    return np.quantile(draws, [tail, 1 - tail])


def burgers(base):
    plan = read(base / "plan.json")
    summary = read(base / "confirmation.json")
    ids = plan["confirmation_ids"]
    require(len(set(ids)) == len(ids) == summary["trajectories"] == 500, "Burgers cohort size")
    training_plan = base.parent / "time_fno_baseline_v1" / "plan.json"
    if training_plan.is_file():
        split = read(training_plan)
        train, dev = split["train_ids"], split["val_ids"]
        require(len(train) == len(set(train)) == 100, "Burgers training cohort size")
        require(len(dev) == len(set(dev)) == 200, "Burgers development cohort size")
        require(len(set(train + dev + ids)) == 800, "Overlap across Burgers trajectory splits")
        print("Burgers split verified: 100 training, 200 development and 500 holdout IDs are disjoint.")
    else:
        print("Burgers split check skipped: time_fno_baseline_v1/plan.json is absent from the results directory.")
    means = {}
    print("Burgers locked holdout (500 trajectories; 3 fitted seeds)")
    for arm, models in plan["models"].items():
        scores = []
        require(sorted(model["seed"] for model in models) == [0, 1, 2], f"Burgers seeds: {arm}")
        for model in models:
            row = read(base / "runs" / f"{arm}_s{model['seed']}.json")
            require(row["seed"] == model["seed"] and row["identity"]["model"] == model["sha256"],
                    f"Burgers model identity: {arm}")
            case_scores = np.asarray(row["per_sample"])
            require(case_scores.shape == (len(ids),), f"Burgers trajectory count: {arm}")
            check(case_scores.mean(), row["primary"])
            scores.append(case_scores)
        means[arm] = np.mean(scores, axis=0)
        check(means[arm].mean(), summary["groups"][arm]["mean"])
        print(f"  {arm}: {means[arm].mean():.6f}")
    for name, arm, comparator in plan["contrasts"]:
        delta = means[arm] - means[comparator]
        interval = bootstrap_interval(delta, plan["bootstrap_seed"], plan["bootstrap_replicates"],
                                      plan["alpha"] / (2 * plan["multiplicity"]))
        saved = summary["comparisons"][name]
        gain = -delta.mean() / means[comparator].mean()
        check(delta.mean(), saved["difference"])
        check(gain, saved["relative_gain"])
        check(interval, saved["interval"])
        require(bool(gain >= plan["min_relative_gain"] and interval[1] < 0) == saved["success"],
                f"Burgers decision: {name}")
        print(f"  {name}: {delta.mean():+.6f} [{interval[0]:+.6f}, {interval[1]:+.6f}]")


def allen_frozen(base):
    plan = read(base / "plan.json")
    summary = read(base / "summary.json")
    file = base / "confirmation_data.npz"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    require(digest == summary["data_file_sha256"], "Allen-Cahn evaluation data checksum")
    ids = plan["confirmation_ids"]
    require(ids == summary["confirmation_ids"] == list(range(320000, 320200)), "Allen-Cahn cohort")
    for group in ("old_trajectory_ids", "retired_unscored_ids", "solver_qa_ids"):
        require(set(ids).isdisjoint(plan[group]), f"Allen-Cahn overlap with {group}")
    with np.load(file, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"], ids)
        require(data["y"].shape == (200, 5, 256), "Allen-Cahn field dimensions")
        np.testing.assert_array_equal(data["x"], data["y"][:, 0])
        check(data["times"], [0, 0.05, 0.125, 0.25, 0.5])
    print("Allen-Cahn frozen models (200 trajectories; 24 fits)")
    comparison = plan["primary_comparison"]
    for offset, condition in enumerate(("dense", "sparse")):
        record = summary["conditions"][condition]
        columns = [1, 2, 3, 4] if condition == "dense" else [1, 2, 3]
        means = {}
        for arm in plan["arms"]:
            cases = []
            for seed in plan["seeds"]:
                row = read(base / "runs" / f"{condition}__{arm}__s{seed}.json")
                require(row["trajectory_ids"] == ids and row["data_sha256"] == digest,
                        f"Allen-Cahn case ordering or data hash: {condition}/{arm}/{seed}")
                key = f"{condition}/{arm}_s{seed}"
                require(row["model_key"] == key and row["weights_sha256"] == plan["models"][key]["weights_sha256"],
                        f"Allen-Cahn model identity: {key}")
                field = row["field"]
                table = np.asarray(field["per_case_by_time"])
                require(table.shape == (len(ids), 5) and field["primary_columns"] == columns,
                        f"Allen-Cahn time grid: {key}")
                score = table[:, columns].mean(axis=1)
                check(score, field["per_case_primary"])
                cases.append(score)
            means[arm] = np.mean(cases, axis=0)
            check(means[arm].mean(), record["arms"][arm]["mean"])
        delta = means[comparison["arm_a"]] - means[comparison["arm_b"]]
        interval = bootstrap_interval(delta, comparison["bootstrap_seed"] + offset,
                                      comparison["bootstrap_replicates"],
                                      (1 - comparison["two_sided_per_condition_confidence"]) / 2)
        saved = record["primary_interval_minus_pointwise"]
        check(delta.mean(), saved["mean"])
        check(interval, saved["bootstrap_ci"])
        print(f"  {condition} interval minus pointwise: {delta.mean():+.4e} "
              f"[{interval[0]:+.4e}, {interval[1]:+.4e}]")


def allen_development(base):
    plan = read(base / "plan.json")
    summary = read(base / "summary.json")
    ids = plan["assessment_ids"]
    require(len(set(ids)) == len(ids) == 100 and set(ids).isdisjoint(plan["tune_ids"]),
            "Allen-Cahn development assessment/tuning split")
    print("Allen-Cahn reused development pool (100 assessment trajectories; 3 fits per arm)")
    for condition in ("dense", "sparse"):
        data = read(base / f"{condition}_assessment.json")
        require(data["ids"] == ids, "Allen-Cahn development case ordering")
        scores = {}
        for arm, rows in data["rows"].items():
            cases = np.asarray([row["per_case"] for row in rows])
            require(cases.shape == (3, len(ids)), f"Allen-Cahn development case count: {arm}")
            scores[arm] = cases.mean(axis=1)
            check(scores[arm], [row["field"] for row in rows])
            check(scores[arm].mean(), summary["groups"][condition][arm]["field"])
        selected = summary["selected"][condition]
        sparse_checks = []
        for comparator in (selected["curvature"], "decoupled"):
            delta = scores["coupled"] - scores[comparator]
            gain = -delta.mean() / scores[comparator].mean()
            saved = summary["comparisons"][condition][comparator]
            check(delta, saved["seed_differences"])
            check(gain, saved["relative_gain"])
            print(f"  {condition} coupled gain vs {comparator}: {gain:+.2%}")
            if condition == "sparse":
                grid = selected["grid"]
                interior = all(min(grid) < selected["chosen"][arm] < max(grid)
                               for arm in (comparator, "coupled"))
                sparse_checks.append(gain >= plan["gate"] and np.all(delta[1:] < 0) and interior)
        if condition == "sparse":
            advance = all(sparse_checks)
            require(advance == summary["advance"], "Allen-Cahn development decision")
            print(f"  advance to independent retraining: {advance}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results",
                        help="directory containing the three archived study directories")
    results = parser.parse_args().results
    burgers(results / "fno_regularization_confirmation_v1")
    allen_frozen(results / "allen_cahn_fresh_confirmation_v2")
    allen_development(results / "allen_coupling_dev_v1")
    print("All comparisons matched the archived results.")
