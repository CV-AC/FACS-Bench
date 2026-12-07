"""Fig. 3 — effect of neutral-frame identity in the Reference diagnosis.

Per model: change in F1 relative to Solo with a matched and with a mismatched
neutral reference, for Subtle (left) and Salient (right) activations. Models are
on the y-axis, sorted by mean matched gain; closed-source models come last.

    python scripts/figures/fig_reference_effect.py --results-dir outputs/paper
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42   # embed TrueType, not Type 3 (AAAI)
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from facs_bench.constants import REGIME_NAMES
from facs_bench.models import API_MODELS, display_name
from facs_bench.tables import reference_table

C_MATCH, C_MIS = "#57A1DE", "#55D482"
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e6e6e4"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out", default="figures/fig_reference_effect")
    args = ap.parse_args()

    t = reference_table(args.results_dir)
    mean_gain = lambda m: sum(t[m][r]["d_matched"] for r in REGIME_NAMES) / len(REGIME_NAMES)
    open_order = sorted((m for m in t if m not in API_MODELS), key=mean_gain, reverse=True)
    closed = [m for m in t if m in API_MODELS]
    order = open_order + closed
    # closed-source models sit below a small gap
    ys = list(range(len(open_order))) + [len(open_order) + 0.6 + i for i in range(len(closed))]

    values = [t[m][r][k] for m in order for r in REGIME_NAMES for k in ("d_matched", "d_mismatched")]
    pad = (max(values) - min(values)) * 0.06
    xlim = (min(values) - pad, max(values) + pad)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 6.2))
    h = 0.4
    for ax, regime in zip(axes, REGIME_NAMES):
        ax.barh([y - h / 2 for y in ys], [t[m][regime]["d_matched"] for m in order], h,
                color=C_MATCH, label=r"$\Delta$ Matched", zorder=3)
        ax.barh([y + h / 2 for y in ys], [t[m][regime]["d_mismatched"] for m in order], h,
                color=C_MIS, label=r"$\Delta$ Mismatched", zorder=3)
        ax.axvline(0, color=INK, lw=1.0, zorder=4)
        if closed:
            ax.axhline((ys[len(open_order) - 1] + ys[len(open_order)]) / 2, color=GRID, lw=0.8, zorder=0)
        ax.set_xlim(*xlim)
        ax.xaxis.set_major_locator(MultipleLocator(20))
        ax.grid(axis="x", which="major", color=GRID, lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.spines["bottom"].set_linewidth(0.8)
        ax.tick_params(axis="x", length=0, labelsize=8.5, colors=MUTED)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(r"$\Delta$F1", fontsize=11, color=INK)
        ax.set_ylim(min(ys) - 0.7, max(ys) + 0.7)
        ax.invert_yaxis()
        ax.set_yticks(ys)
        ax.set_yticklabels([display_name(m) for m in order] if regime == REGIME_NAMES[0] else [],
                           fontsize=9, color=INK)
        ax.set_title(regime.capitalize(), fontsize=11, fontweight="bold", color=INK, loc="left")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 1.02), handlelength=1.1, columnspacing=1.6)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"saved {args.out}.pdf / .png")
