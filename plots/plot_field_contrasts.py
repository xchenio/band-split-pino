"""Plot paired changes in field error from the completed Allen-Cahn development ablation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "results" / "allen_coupling_dev_v1"
CONDITIONS = ("dense", "sparse")
CURVATURE_NAMES = {"full": "full band", "low": "modes 0–16"}


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def paired_gains(condition, summary):
    assessment = read(f"{condition}_assessment.json")
    if assessment["plan"] != summary["plan"] or len(set(assessment["ids"])) != 100:
        raise ValueError(f"{condition}: incomplete or mismatched assessment")

    curvature = summary["selected"][condition]["curvature"]
    rows = assessment["rows"]
    fields = {}
    for family in ("coupled", curvature, "decoupled"):
        if len(rows[family]) != 3:
            raise ValueError(f"{condition}/{family}: expected three fits")
        fields[family] = np.array([row["field"] for row in rows[family]])
        for seed, row in enumerate(rows[family]):
            if row["pairing"] != rows["coupled"][seed]["pairing"] or len(row["per_case"]) != 100:
                raise ValueError(f"{condition}/{family}/s{seed}: unpaired fit or missing case")
            np.testing.assert_allclose(row["field"], np.mean(row["per_case"]), rtol=1e-10)
        np.testing.assert_allclose(fields[family].mean(),
                                   summary["groups"][condition][family]["field"], rtol=1e-10)

    gains = {}
    for family in (curvature, "decoupled"):
        baseline = fields[family]
        per_seed = 100 * (1 - fields["coupled"] / baseline)
        aggregate = 100 * (1 - fields["coupled"].mean() / baseline.mean())
        recorded = summary["comparisons"][condition][family]
        np.testing.assert_allclose(fields["coupled"] - baseline, recorded["seed_differences"],
                                   rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(aggregate, 100 * recorded["relative_gain"],
                                   rtol=1e-10, atol=1e-12)
        gains[family] = np.append(per_seed, aggregate)
    return curvature, gains


def main():
    summary = read("summary.json")  # Written atomically after both assessments.
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True})
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.95), sharey=True)
    fig.subplots_adjust(left=.104, right=.985, bottom=.33, top=.72, wspace=.13)
    fig.suptitle("Allen–Cahn field error on 100 development cases",
                 fontsize=13, fontweight="bold", y=.985)

    x = np.arange(4)
    markers = [dict(marker="o", color="#345971", markerfacecolor="white"),
               dict(marker="s", color="#332c29", markerfacecolor="#332c29")]
    for ax, condition in zip(axes, CONDITIONS):
        curvature, gains = paired_gains(condition, summary)
        ax.axvspan(2.54, 3.48, color=".95", zorder=0)
        ax.grid(axis="y", color=".87", linewidth=.6)
        ax.axhline(0, color=".22", lw=1.0)
        if condition == "sparse":
            ax.plot([2.54, 3.48], [1, 1], color=".12", linestyle=(0, (3, 2)), lw=1.3)
        for family, offset, style in zip((curvature, "decoupled"), (-.09, .09), markers):
            values = gains[family]
            ax.plot(x + offset, values, linestyle="none", markersize=5.8,
                    markeredgewidth=1.3, zorder=3, **style)
            ax.annotate(f"{values[-1]:+.2f}%", (3, values[-1]),
                        xytext=(0, 6 if offset < 0 else -7), textcoords="offset points",
                        ha="center", va="bottom" if offset < 0 else "top",
                        fontsize=7.5, color=style["color"])
            print(condition, family, "seed 0 / 1 / 2 / aggregate (%):",
                  " / ".join(f"{v:+.6f}" for v in values))
        n_labels = 5 if condition == "dense" else 2
        ax.set_title(f"{condition.capitalize()} ({n_labels} time labels)\n"
                     f"Selected curvature: {CURVATURE_NAMES[curvature]}",
                     fontsize=9.3, pad=8)
        ax.set_xticks(x, ["Seed 0", "Seed 1", "Seed 2", "Aggregate"], fontsize=8)
        ax.set_xlim(-.4, 3.48)
        ax.margins(y=.17)
    axes[0].set_ylabel("Reduction in relative field error (%)")
    handles = [Line2D([], [], linestyle="none", ms=5.8, **s) for s in markers]
    fig.legend(handles, ["PDE vs. selected curvature", "PDE vs. cross term removed"],
               loc="upper center", bbox_to_anchor=(.52,.905), ncol=2, frameon=False)
    fig.text(.08,.19,"Gain = 100 × (1 − PDE / comparator) on three interior times. Positive values favor the PDE.",
             fontsize=8.2)
    fig.text(.08,.14,"Aggregate uses three-seed mean errors. The 1% line applies to both sparse aggregates.",
             fontsize=8.2)
    fig.text(.08,.09,"The exploratory decision also checks seeds 1 and 2 and tuning-grid boundaries.", fontsize=8.2)
    sparse = summary["selected"]["sparse"]
    names = {"coupled": "PDE", "decoupled": "cross term removed", sparse["curvature"]: "curvature"}
    edges = [f"{name} ({sparse['chosen'][key]:g})" for key, name in names.items() if sparse["edge"][key]]
    fig.text(.08,.04,"Sparse selections at a grid boundary: " + (", ".join(edges) or "none") + ".",
             fontsize=8.2)
    out = ROOT / "generated"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "field_error_contrasts.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
