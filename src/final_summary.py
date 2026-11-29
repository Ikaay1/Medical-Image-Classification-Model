"""Bring every method's results into one comparison (final report).

Usage:
    python -m src.final_summary

Reads the bootstrap results (and the cost benchmark, if it has been run) and
answers one question per test condition: which method is best, and is it
clearly best? A method "wins" a condition only when the paired bootstrap says
it beats every other method by a real margin (95% interval excludes zero and
the difference is at least config.PRACTICAL_DIFFERENCE). Otherwise the cell
lists every method that cannot be separated from the best one.

Temperature scaling is scored like every other method. It never separates
from softmax on AUROC, so wherever softmax is best the cell shows a tie
between the two.

No model is run. Everything comes from outputs/metrics/.

Outputs:
    outputs/metrics/final_summary.json
    outputs/figures/final_summary.png
"""

from __future__ import annotations

import json
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from . import config, degradations
from .evaluate_detection import METHOD_COLORS, METHOD_LABELS

METRICS = {"auroc": True, "ece": False}       # metric -> higher is better
SHORT = {"softmax": "Soft", "temperature": "Temp", "mc_dropout": "MCD", "ensemble": "Ens"}
CORRUPTION_TITLES = {"gaussian_noise": "Noise", "gaussian_blur": "Blur",
                     "contrast": "Contrast", "stain_shift": "Stain shift"}


def pair_verdict(differences: dict, a: str, b: str, metric: str, higher_better: bool) -> int:
    """+1 if `a` is really better than `b`, -1 if really worse, 0 otherwise."""
    key, sign = f"{a}_minus_{b}", 1
    if key not in differences:
        key, sign = f"{b}_minus_{a}", -1
    d = differences[key][metric]
    if d["verdict"] != "real":
        return 0
    better = (d["value"] * sign > 0) == higher_better
    return 1 if better else -1


def best_methods(row: dict, methods: list[str], metric: str, higher_better: bool) -> list[str]:
    """The best method by point value, plus every method not really worse than it."""
    values = {m: row["methods"][m][metric]["value"] for m in methods}
    top = max(values, key=values.get) if higher_better else min(values, key=values.get)
    tied = [m for m in methods
            if m == top or pair_verdict(row["differences"], top, m, metric, higher_better) != 1]
    return sorted(tied, key=methods.index)


def main() -> None:
    boot = json.loads((config.METRIC_DIR / "bootstrap_ci.json").read_text())
    methods = boot["methods"]
    rows = {(r["corruption"], r["severity"]): r for r in boot["results"]}
    clean = rows[("gaussian_noise", 0)]
    corruptions = list(degradations.CORRUPTIONS)
    sevs = range(1, config.NUM_SEVERITIES + 1)

    summary = {"methods": methods, "practical_difference": boot["practical_difference"],
               "per_condition": [], "averages": {}, "wins": {}}

    for (c, s), row in sorted(rows.items(), key=lambda kv: (corruptions.index(kv[0][0]), kv[0][1])):
        if s == 0 and c != "gaussian_noise":
            continue   # the clean condition is stored once per corruption; keep one copy
        entry = {"corruption": c if s else "clean", "severity": s}
        for metric, hb in METRICS.items():
            entry[metric] = {m: row["methods"][m][metric]["value"] for m in methods}
            entry[f"{metric}_best"] = best_methods(row, methods, metric, hb)
        entry["accuracy"] = {m: row["methods"][m]["accuracy"]["value"] for m in methods}
        summary["per_condition"].append(entry)

    shifted = [e for e in summary["per_condition"] if e["severity"] > 0]
    for metric in list(METRICS) + ["accuracy"]:
        summary["averages"][metric] = {
            m: float(np.mean([e[metric][m] for e in shifted])) for m in methods}
    for metric in METRICS:
        summary["wins"][metric] = {
            "sole_winner": {m: sum(e[f"{metric}_best"] == [m] for e in shifted) for m in methods},
            "best_or_tied": {m: sum(m in e[f"{metric}_best"] for e in shifted) for m in methods},
        }
        # Per corruption, how often each method is the sole winner.
        summary["wins"][metric]["by_corruption"] = {
            c: {m: sum(e[f"{metric}_best"] == [m] for e in shifted if e["corruption"] == c)
                for m in methods}
            for c in corruptions}

    cost_path = config.METRIC_DIR / "method_cost.json"
    if cost_path.exists():
        cost = json.loads(cost_path.read_text())["results"]
        summary["cost"] = {m: {k: cost[m][k] for k in
                               ("trained_models", "forward_passes_per_image",
                                "time_relative_to_softmax", "storage_mb",
                                "training_minutes_estimate")} for m in methods}

    out = config.METRIC_DIR / "final_summary.json"
    out.write_text(json.dumps(summary, indent=2))

    # ---- Figure: who wins each condition ---------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    by_key = {(e["corruption"], e["severity"]): e for e in summary["per_condition"]}
    titles = {"auroc": "Error detection (AUROC, higher is better)",
              "ece": "Calibration error (ECE, lower is better)"}
    for ax, metric in zip(axes, METRICS):
        cols = ["Clean"] + [f"Level {s}" for s in sevs]
        # Clean images are the same for every corruption, so they get one
        # cell spanning all rows instead of four identical copies.
        cells = [(by_key[("clean", 0)], 0, 0, len(corruptions))]
        for i, c in enumerate(corruptions):
            y = len(corruptions) - 1 - i
            cells += [(by_key[(c, j)], j, y, 1) for j in sevs]
        for e, j, y, h in cells:
            best = e[f"{metric}_best"]
            if len(best) == 1:
                ax.add_patch(Rectangle((j, y), 1, h, color=METHOD_COLORS[best[0]], alpha=0.85))
                txt_color = "white"
            else:
                # Split the cell into vertical stripes, one per tied method.
                w = 1 / len(best)
                for k, m in enumerate(best):
                    ax.add_patch(Rectangle((j + k * w, y), w, h,
                                           color=METHOD_COLORS[m], alpha=0.35))
                txt_color = "black"
            top = best[0] if len(best) == 1 else max(
                best, key=lambda m: e[metric][m] * (1 if METRICS[metric] else -1))
            if len(best) <= 2:
                label = "/".join(SHORT[m] for m in best)
            elif h > 1:
                label = "\n".join(SHORT[m] for m in best)
            else:
                label = f"{len(best)}-way tie"
            label_y, value_y = (y + 0.62, y + 0.3) if h == 1 else (y + h / 2 + 0.2, y + h / 2 - 0.25)
            ax.text(j + 0.5, label_y, label, ha="center", va="center",
                    fontsize=8.5, color=txt_color, fontweight="bold")
            ax.text(j + 0.5, value_y, f"{e[metric][top]:.3f}", ha="center", va="center",
                    fontsize=8.5, color=txt_color)
        ax.set_xlim(0, len(cols))
        ax.set_ylim(0, len(corruptions))
        ax.set_xticks(np.arange(len(cols)) + 0.5, cols)
        ax.set_yticks(np.arange(len(corruptions)) + 0.5,
                      [CORRUPTION_TITLES[c] for c in reversed(corruptions)])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for x in range(1, len(cols)):
            ax.axvline(x, color="white", lw=2)
        for y in range(1, len(corruptions)):
            ax.axhline(y, xmin=1 / len(cols), color="white", lw=2)
        ax.set_title(titles[metric], fontsize=11)
    handles = [Rectangle((0, 0), 1, 1, color=METHOD_COLORS[m], alpha=0.85) for m in methods]
    fig.legend(handles, [f"{METHOD_LABELS[m]} ({SHORT[m]})" for m in methods],
               loc="lower center", ncol=len(methods), frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig_path = config.FIGURE_DIR / "final_summary.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    # ---- Console summary --------------------------------------------------
    print(f"Averages over {len(shifted)} changed conditions:")
    print(f"  {'method':<12s} {'AUROC':>7s} {'ECE':>7s} {'acc':>7s}")
    for m in methods:
        a = summary["averages"]
        print(f"  {m:<12s} {a['auroc'][m]:>7.3f} {a['ece'][m]:>7.3f} {a['accuracy'][m]:>7.3f}")
    for metric in METRICS:
        w = summary["wins"][metric]
        print(f"\n{metric}: sole winner {w['sole_winner']}")
        print(f"{metric}: best or tied {w['best_or_tied']}")
        for c, d in w["by_corruption"].items():
            print(f"    {c:<15s} {d}")
    print(f"\nSaved {out}\nSaved {fig_path}")


if __name__ == "__main__":
    main()
