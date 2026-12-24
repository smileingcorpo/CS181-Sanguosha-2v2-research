"""Compact figures for the v0.3 multi-training-seed study."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def load_curves(root: Path, method: str):
    curves = {}
    for folder in sorted(root.glob(f"{method}_seed*")):
        path = folder / "evaluations.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        values = {int(row["steps"]): float(row["win_rate"])
                  for row in rows if row.get("split") == "validation"}
        if values:
            seed = folder.name.rsplit("seed", 1)[-1]
            curves[seed] = values
    return curves


def learning(root: Path):
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    palette = {"mappo": ("#2166ac", "MAPPO"), "vdma": ("#b35806", "VDMA core")}
    plotted = False
    for method, (color, label) in palette.items():
        curves = load_curves(root, method)
        steps = sorted(set.intersection(*(set(curve) for curve in curves.values()))) if curves else []
        for seed, curve in curves.items():
            ax.plot([x/1000 for x in steps], [curve[x] for x in steps],
                    color=color, alpha=.18, lw=.9)
        if steps:
            values = np.array([[curve[x] for x in steps] for curve in curves.values()])
            mean = values.mean(axis=0)
            if values.shape[0] > 1:
                sem = values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
                err = 1.96 * sem
                ax.fill_between(np.array(steps)/1000, np.clip(mean-err,0,1),
                                np.clip(mean+err,0,1), color=color, alpha=.16)
            ax.plot(np.array(steps)/1000, mean, marker="o", color=color, lw=2.0,
                    label=f"{label} (n={values.shape[0]})")
            plotted = True
    ax.axhline(.5, color="#555", lw=.8, ls="--")
    ax.set(xlabel="Training decisions (thousand)", ylabel="Validation win rate", ylim=(0,1))
    ax.grid(alpha=.2)
    if plotted:
        ax.legend(frameon=False)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        tmp = root / f"multiseed_learning_curve.tmp.{suffix}"
        fig.savefig(tmp, dpi=220)
        tmp.replace(root / f"multiseed_learning_curve.{suffix}")
    plt.close(fig)


def tournament(root: Path):
    summary_path = root / "formal_benchmark" / "summary.json"
    if not summary_path.exists():
        return
    report = json.loads(summary_path.read_text(encoding="utf-8"))
    groups = report["groups"]
    lines = ["# v0.3 blind-test results", "",
             "Checkpoints selected using validation only. All configured training seeds included.",
             "Win rates are from the left-hand policy perspective; draws are not wins.",
             "Intervals use crossed resampling of independent training seeds and common game-seed pairs.",
             "Seat swaps are kept in the same block. No multiple-comparison adjustment.", "",
             "| Match | Training seeds | Games | Mean win rate | 95% crossed-bootstrap CI |",
             "|---|---:|---:|---:|---:|"]
    for name, item in groups.items():
        low, high = item["crossed_bootstrap_95_ci"]
        lines.append(f"| {name} | {item['n_training_seeds']} | {item['pooled_games']} | "
                     f"{item['mean_training_seed_win_rate']:.1%} | {low:.1%} to {high:.1%} |")
    lines += ["", "VDMA in this batch uses one-step TD; the earlier seed-731 pilot used eight-step returns.",
              "Equal environment-decision budgets do not mean equal optimizer updates or equal runtime.",
              "These are results against specified opponents, not proof of an optimal or general policy."]
    (root / "BLIND_TEST_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    specs = [("mappo_vs_fixed", "MAPPO vs fixed", "#2166ac"),
             ("vdma_vs_fixed", "VDMA vs fixed", "#b35806"),
             ("mappo_vs_vdma", "MAPPO vs VDMA", "#1b7837")]
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    y = np.arange(len(specs))
    for index, (key, label, color) in enumerate(specs):
        item = groups[key]
        mean = item["mean_training_seed_win_rate"]
        lo, hi = item["crossed_bootstrap_95_ci"]
        ax.errorbar(mean, index, xerr=[[mean-lo], [hi-mean]], fmt="o", color=color,
                    capsize=4, ms=5, lw=1.6)
        ax.text(.99, index, f"n={item['n_training_seeds']}", ha="right", va="center", fontsize=8)
    ax.axvline(.5, color="#555", lw=.8, ls="--")
    ax.set_yticks(y, [spec[1] for spec in specs])
    ax.set(xlabel="Win rate (crossed-bootstrap 95% CI)", xlim=(0,1))
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        tmp = root / f"multiseed_tournament.tmp.{suffix}"
        fig.savefig(tmp, dpi=220)
        tmp.replace(root / f"multiseed_tournament.{suffix}")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    learning(a.root)
    tournament(a.root)


if __name__ == "__main__":
    main()
