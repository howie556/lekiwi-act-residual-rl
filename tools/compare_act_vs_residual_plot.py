"""Reusable comparison plotter for ACT-only vs ACT+Residual PPO experiments (CPU-only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_comparison(results_json: Path, out_png: Path) -> None:
    data = json.loads(results_json.read_text(encoding="utf-8"))
    methods = list(data.keys())
    metrics = ["success_rate", "mean_return", "smoothness", "drop_rate"]
    labels = ["Success Rate", "Mean Return", "Smoothness", "Drop Rate"]

    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 4))
    colors = ["#2563eb", "#16a34a", "#d97706", "#64748b"]
    for ax, m, lbl in zip(axes, metrics, labels):
        vals = [float(data[k].get(m, 0.0)) for k in methods]
        bars = ax.bar(methods, vals, color=colors[: len(methods)], width=0.55)
        ax.set_title(lbl, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("ACT-Only vs ACT + Residual PPO Comparison", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_json", type=Path)
    parser.add_argument("out_png", type=Path)
    args = parser.parse_args()
    plot_comparison(args.results_json, args.out_png)
    print("Saved comparison chart:", args.out_png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
