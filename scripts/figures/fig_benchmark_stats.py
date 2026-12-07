"""Benchmark statistics (appendix Figs. I and II), from the released manifests only.

  fig_intensity_distribution  positive pairs per AU and native intensity level
  fig_sample_counts           positive / negative pairs per AU, split and regime

    python scripts/figures/fig_benchmark_stats.py
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from facs_bench.constants import BENCHMARK_AUS, REGIME_NAMES, REGIMES, SPLITS
from facs_bench.paths import benchmark_json

LEVEL_COLORS = {1: "#c6dbef", 2: "#6baed6", 3: "#fdd0a2", 4: "#fd8d3c", 5: "#d94801"}


def samples(regime: str, split: str) -> list[dict]:
    return json.load(open(benchmark_json(regime, split)))["samples"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="figures")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(BENCHMARK_AUS))

    # Fig. I — intensity distribution of positives (train + test)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, regime in zip(axes, REGIME_NAMES):
        cnt = Counter((s["au"], s["intensity"]) for split in SPLITS for s in samples(regime, split)
                      if s["binary_label"] == 1)
        bottom = np.zeros(len(BENCHMARK_AUS))
        cfg = REGIMES[regime]
        for level in range(cfg["intensity_min"], cfg["intensity_max"] + 1):
            h = np.array([cnt[(au, level)] for au in BENCHMARK_AUS])
            ax.bar(x, h, bottom=bottom, color=LEVEL_COLORS[level], label=f"Intensity {level}")
            bottom += h
        ax.set_xticks(x); ax.set_xticklabels(BENCHMARK_AUS, rotation=45, fontsize=8)
        ax.set_title(f"{cfg['name']} (intensity {cfg['intensity_min']}-{cfg['intensity_max']})")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Number of positive samples")
    fig.tight_layout()
    fig.savefig(out / "fig_intensity_distribution.pdf", bbox_inches="tight")
    fig.savefig(out / "fig_intensity_distribution.png", dpi=200, bbox_inches="tight")

    # Fig. II — positive / negative counts by AU, split and regime
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    styles = {("train", 1): "#08519c", ("train", 0): "#9ecae1", ("test", 1): "#a63603", ("test", 0): "#fdae6b"}
    for ax, regime in zip(axes, REGIME_NAMES):
        for i, split in enumerate(SPLITS):
            cnt = Counter((s["au"], s["binary_label"]) for s in samples(regime, split))
            pos = np.array([cnt[(au, 1)] for au in BENCHMARK_AUS])
            neg = np.array([cnt[(au, 0)] for au in BENCHMARK_AUS])
            off = (i - 0.5) * 0.4
            ax.bar(x + off, pos, width=0.38, color=styles[(split, 1)], label=f"{split.capitalize()}, positive")
            ax.bar(x + off, neg, width=0.38, bottom=pos, color=styles[(split, 0)],
                   label=f"{split.capitalize()}, negative")
        ax.set_xticks(x); ax.set_xticklabels(BENCHMARK_AUS, rotation=45, fontsize=8)
        ax.set_title(REGIMES[regime]["name"])
    axes[0].set_ylabel("Number of image–AU pairs")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_sample_counts.pdf", bbox_inches="tight")
    fig.savefig(out / "fig_sample_counts.png", dpi=200, bbox_inches="tight")
    print(f"saved figures under {out}/")
