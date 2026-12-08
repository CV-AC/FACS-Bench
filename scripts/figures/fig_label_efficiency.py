"""Fig. 5 — label efficiency of AU-specific linear probes.

Reads <results>/readout/label_efficiency.json (scripts/run_label_efficiency.py).

    python scripts/figures/fig_label_efficiency.py --results-dir outputs/paper
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42   # embed TrueType, not Type 3 (AAAI)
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
# Drawn at the AAAI column width and included unscaled, so the sizes below are the
# printed sizes (AAAI requires >= 7 pt).
FIGSIZE = (3.3, 1.438)
FS, FS_HEAD = 7.3, 8.0

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out", default="figures/fig_label_efficiency")
    args = ap.parse_args()

    le = json.load(open(results_dir(args.results_dir) / "readout" / "label_efficiency.json"))
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True, layout="constrained")
    swin_f1 = {}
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
            ax.fill_between(XS, lo, hi, color=color, alpha=0.15, linewidth=0, zorder=2)
            ax.plot(XS, y, "-o", color=color, lw=1.0, ms=2.8, label=display_name(m), zorder=4,
                    markeredgecolor="white", markeredgewidth=0.3)
        swin = load_result(baseline_dir("swin_b", regime, root=args.results_dir) / "test_results.json")
        if swin is not None:
            swin_f1[regime] = 100 * swin["mean_f1"]
            ax.axhline(swin_f1[regime], color="#9a9a96", lw=0.9, ls=(0, (1, 1.6)), zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(XS)
        ax.set_xticklabels(["16", "32", "64", "128", "256", "all"])
        ax.set_xlim(XS[0] / 1.25, XS[-1] * 1.25)
        ax.set_yticks(range(20, 81, 20))
        ax.set_yticks(range(10, 81, 10), minor=True)
        ax.set_title(regime.capitalize(), fontsize=FS_HEAD, fontweight="bold", color=INK, loc="left", pad=2)
        ax.grid(axis="y", which="both", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED); ax.spines[s].set_linewidth(0.6)
        ax.tick_params(which="both", length=0, labelsize=FS, colors=MUTED, pad=2)
    axes[0].set_ylim(10, 84)
    axes[0].set_ylabel("F1", fontsize=FS_HEAD, color=INK, labelpad=1)
    # one x-label for both panels
    fig.supxlabel("training examples per AU", fontsize=FS_HEAD, color=INK)

    # At column width one legend does not fit inside a panel: the InternVL entries
    # go in the free area of the Subtle panel, the Qwen entries in that of the
    # Salient panel, and the Swin-B line is labelled directly.
    handles, labels = axes[1].get_legend_handles_labels()
    kw = dict(frameon=False, fontsize=FS, handlelength=1.0, handletextpad=0.4,
              labelspacing=0.15, borderpad=0, borderaxespad=0.25)
    for ax, family, loc in ((axes[0], "InternVL", "upper left"), (axes[1], "Qwen", "lower right")):
        keep = [(h, l) for h, l in zip(handles, labels) if l.startswith(family)]
        if keep:
            ax.legend(*zip(*keep), loc=loc, **kw)
    if REGIME_NAMES[0] in swin_f1:
        axes[0].annotate("Swin-B", (XS[-1] * 1.2, swin_f1[REGIME_NAMES[0]]), xytext=(0, 1.5),
                         textcoords="offset points", ha="right", va="bottom", fontsize=FS, color=MUTED)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.03)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=400)
    print(f"saved {args.out}.pdf / .png")
