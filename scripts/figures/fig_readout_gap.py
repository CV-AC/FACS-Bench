"""Fig. 4 — readout accessibility of frozen VLM representations.

Per model a segment from the null-adjusted information of the native VLM
prediction to that of the linear probe (bits per AU); vertical lines mark the
supervised references (if their predictions are available).

    python scripts/figures/fig_readout_gap.py --results-dir outputs/paper
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42   # embed TrueType, not Type 3 (AAAI)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from facs_bench.baselines.cnn import baseline_dir
from facs_bench.constants import REGIME_NAMES
from facs_bench.models import display_name
from facs_bench.readout.gap_table import build
from facs_bench.readout.vinfo import info_rows_from_json, macro

C_ANS, C_PROBE = "#57A1DE", "#55D482"
LINE, INK, MUTED, GRID = "#c8c8c4", "#2b2b2b", "#6b6b6b", "#e6e6e4"
REF_STYLE = {"resnet50": ("ResNet-50", "#c07f2a", (0, (5, 2))),
             "swin_b": ("Swin-B", "#7a7a76", (0, (1, 1.4)))}


def reference_info(arch: str, regime: str, root) -> "float | None":
    rows = info_rows_from_json(baseline_dir(arch, regime, root=root) / "predictions.json")
    return None if not rows else macro(rows, "mi") - macro(rows, "null")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out", default="figures/fig_readout_gap")
    args = ap.parse_args()

    gap = build(root=args.results_dir, verbose=False)
    order = sorted(gap["salient"], key=lambda m: -gap["salient"][m]["gap"])

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 5.4))
    for ax, regime in zip(axes, REGIME_NAMES):
        xmax = 0.0
        for arch, (label, color, ls) in REF_STYLE.items():
            v = reference_info(arch, regime, args.results_dir)
            if v is not None:
                ax.axvline(v, color=color, lw=1.1, ls=ls, zorder=1)
                xmax = max(xmax, v)
        for y, m in enumerate(order):
            r = gap[regime][m]
            ax.plot([r["v_reference"], r["v_probe"]], [y, y], color=LINE, lw=2.0, zorder=2,
                    solid_capstyle="round")
            ax.scatter([r["v_reference"]], [y], s=34, color=C_ANS, zorder=3, edgecolor="white", lw=0.6)
            ax.scatter([r["v_probe"]], [y], s=34, color=C_PROBE, zorder=3, edgecolor="white", lw=0.6)
            xmax = max(xmax, r["v_reference"], r["v_probe"])
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([display_name(m) for m in order] if regime == REGIME_NAMES[0] else [],
                           fontsize=9, color=INK)
        ax.set_ylim(-0.7, len(order) - 0.3)
        ax.invert_yaxis()
        ax.set_xlim(-0.01, xmax * 1.12)
        ax.set_xlabel("usable information (bits/AU)", fontsize=10, color=INK)
        ax.set_title(regime.capitalize(), fontsize=11, fontweight="bold", color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.spines["bottom"].set_linewidth(0.8)
        ax.tick_params(axis="x", length=0, labelsize=8.5, colors=MUTED)
        ax.tick_params(axis="y", length=0)

    fig.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ANS, markersize=8,
               label=r"VLM prediction ($\widetilde{I}(\hat{y}^{\mathrm{VLM}})$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_PROBE, markersize=8,
               label=r"linear probe ($\widetilde{I}(\hat{y}^{\mathrm{probe}})$)"),
    ], loc="upper center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.02),
        handletextpad=0.3, columnspacing=1.6)
    axes[0].legend(handles=[Line2D([0], [0], color=c, lw=1.1, ls=ls, label=l)
                            for l, c, ls in REF_STYLE.values()],
                   loc="lower left", frameon=False, fontsize=8.5, handlelength=2.0,
                   title="supervised reference", title_fontsize=8.5, alignment="left",
                   borderaxespad=0.4)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"saved {args.out}.pdf / .png")
