"""Fig. 5 — label efficiency of AU-specific linear probes.

Reads <results>/readout/label_efficiency.json (scripts/run_label_efficiency.py).

    python scripts/figures/fig_label_efficiency.py --results-dir outputs/paper
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from facs_bench.baselines.cnn import baseline_dir
from facs_bench.constants import REGIME_NAMES
from facs_bench.io import load_result
from facs_bench.models import display_name
from facs_bench.paths import results_dir

NS = ["16", "32", "64", "128", "256", "full"]
XS = [16, 32, 64, 128, 256, 512]            # "full" is drawn at 512
COLORS = {
    "internvl3.5-8b": "#9ecae1", "internvl3.5-14b": "#4292c6", "internvl3.5-38b": "#08519c",
    "qwen2.5-vl-7b": "#fdae6b", "qwen2.5-vl-32b": "#fd8d3c", "qwen2.5-vl-72b": "#e6550d",
    "qwen3-vl-8b": "#a63603",
}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e6e6e4"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out", default="figures/fig_label_efficiency")
    args = ap.parse_args()

    le = json.load(open(results_dir(args.results_dir) / "readout" / "label_efficiency.json"))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), sharey=True)
    for ax, regime in zip(axes, REGIME_NAMES):
        for m, color in COLORS.items():
            if m not in le[regime]:
                continue
            c = le[regime][m]
            y = [100 * c["f1"][n] for n in NS]
            lo, hi = [], []
            for n, yv in zip(NS, y):
                seeds = [100 * v for v in c["seed_f1"].get(n, [])]
                sd = np.std(seeds) if len(seeds) >= 2 else 0.0
                lo.append(yv - sd); hi.append(yv + sd)
            ax.fill_between(XS, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(XS, y, "-o", color=color, lw=1.7, ms=4.5, label=display_name(m),
                    markeredgecolor="white", markeredgewidth=0.5)
        swin = load_result(baseline_dir("swin_b", regime, root=args.results_dir) / "test_results.json")
        if swin is not None:
            ax.axhline(100 * swin["mean_f1"], color="#9a9a96", lw=1.3, ls=(0, (1, 1.6)), label="Swin-B")
        ax.set_xscale("log", base=2)
        ax.set_xticks(XS)
        ax.set_xticklabels(["16", "32", "64", "128", "256", "all"])
        ax.set_xlabel("training examples per AU", color=INK)
        ax.set_title(regime.capitalize(), fontweight="bold", color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("F1", color=INK)
    axes[1].legend(loc="lower right", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"saved {args.out}.pdf / .png")
