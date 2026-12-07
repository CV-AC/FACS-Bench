"""Rebuild the paper's result tables from result files.

    # from the released model outputs (no GPU, no source datasets needed)
    python scripts/make_tables.py --results-dir outputs/paper

    # from your own runs
    python scripts/make_tables.py --results-dir results

    --table {1,2,3,reference,all}  which table(s) to print (default: all)
    --per-au                       also print the per-AU appendix tables
    --json OUT.json                dump everything as JSON
"""

import argparse
import json

from facs_bench.constants import BENCHMARK_AUS, REGIME_NAMES
from facs_bench.models import display_name
from facs_bench import tables as T


def f(x, signed=False, w=8):
    if x is None:
        return f"{'–':>{w}}"
    return f"{x:>+{w}.2f}" if signed else f"{x:>{w}.2f}"


def print_table1(t: dict) -> None:
    print("\nTable 1 — capability-level results (F1 / accuracy in %, Readout = Δ x100)")
    print(f"{'':<18}{'Solo':^16}{'Know.':^8}{'Grounding':^16}{'Reference (Δ vs Solo)':^34}{'Readout':^16}")
    print(f"{'model':<18}" + f"{'Subtle':>8}{'Salient':>8}" + f"{'':>8}" + f"{'Subtle':>8}{'Salient':>8}"
          + f"{'Subtle':>17}{'Salient':>17}" + f"{'Subtle':>8}{'Salient':>8}")
    print("-" * 108)
    for m, r in t.items():
        ref = ""
        for regime in REGIME_NAMES:
            v, s = r[f"reference_{regime}"], r[f"solo_{regime}"]
            d = None if None in (v, s) else v - s
            ref += f"{f(v)} ({f(d, True, 6)})"
        print(f"{display_name(m):<18}{f(r['solo_subtle'])}{f(r['solo_salient'])}{f(r['knowledge'])}"
              f"{f(r['grounding_subtle'])}{f(r['grounding_salient'])}{ref}"
              f"{f(r['readout_subtle'], True)}{f(r['readout_salient'], True)}")


def print_table2(t: dict) -> None:
    if not t:
        return
    print("\nTable 2 — supervised references under Solo (mean per-AU F1 in %)")
    print(f"{'':<18}{'Subtle':>8}{'Salient':>8}")
    for arch, name in (("resnet50", "ResNet-50"), ("swin_b", "Swin-B")):
        if arch in t:
            print(f"{name:<18}{f(t[arch]['subtle'])}{f(t[arch]['salient'])}")


def print_table3(t: dict) -> None:
    print("\nTable 3 — effect of providing the AU definition (w/o Def. | w/ Def.)")
    print(f"{'model':<18}{'Knowledge':^18}{'Grounding':^18}{'Solo':^18}")
    print("-" * 72)
    keys = ["knowledge_wo", "knowledge_w", "grounding_wo", "grounding_w", "solo_wo", "solo_w"]
    for m, r in t.items():
        print(f"{display_name(m):<18}" + "".join(f(r[k], w=9) for k in keys))
    means = []
    for k in keys:
        vals = [r[k] for r in t.values() if r[k] is not None]
        means.append(sum(vals) / len(vals) if len(vals) == len(t) else None)
    print("-" * 72)
    print(f"{'Mean':<18}" + "".join(f(v, w=9) for v in means))


def print_reference(t: dict) -> None:
    print("\nReference diagnosis — F1 under Solo / matched / mismatched reference (Fig. 3)")
    hdr = "".join(f"{c:>9}" for c in ("Solo", "Mat.", "ΔMat.", "Mis.", "ΔMis."))
    print(f"{'model':<18}{'Subtle':^45}{'Salient':^45}")
    print(f"{'':<18}{hdr}{hdr}")
    print("-" * 108)
    for m, r in t.items():
        line = f"{display_name(m):<18}"
        for regime in REGIME_NAMES:
            v = r[regime]
            line += (f(v["solo"], w=9) + f(v["matched"], w=9) + f(v["d_matched"], True, 9)
                     + f(v["mismatched"], w=9) + f(v["d_mismatched"], True, 9))
        print(line)


def print_per_au(title: str, t: dict, by_regime: bool = True) -> None:
    for regime in (REGIME_NAMES if by_regime else [None]):
        print(f"\n{title}" + (f" — {regime}" if regime else ""))
        print(f"{'model':<18}" + "".join(f"{au:>7}" for au in BENCHMARK_AUS))
        for m, r in t.items():
            row = r.get(regime, {}) if by_regime else r
            if row:
                print(f"{display_name(m):<18}" + "".join(f(row.get(au), w=7) for au in BENCHMARK_AUS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None, help="default: $FACS_BENCH_RESULTS_DIR or ./results")
    ap.add_argument("--table", default="all", choices=["1", "2", "3", "reference", "all"])
    ap.add_argument("--per-au", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    root = args.results_dir

    out = {}
    if args.table in ("1", "all"):
        out["table1"] = T.table1(root); print_table1(out["table1"])
    if args.table in ("2", "all"):
        out["table2"] = T.table2(root); print_table2(out["table2"])
    if args.table in ("3", "all"):
        out["table3"] = T.table3(root); print_table3(out["table3"])
    if args.table in ("reference", "all"):
        out["reference"] = T.reference_table(root); print_reference(out["reference"])
    if args.per_au:
        out["per_au_knowledge"] = T.per_au_knowledge(root)
        print_per_au("Per-AU Knowledge accuracy", out["per_au_knowledge"], by_regime=False)
        out["per_au_solo"] = T.per_au_detection("solo", root)
        print_per_au("Per-AU Solo F1", out["per_au_solo"])
        out["per_au_grounding"] = T.per_au_grounding(root)
        print_per_au("Per-AU Grounding accuracy", out["per_au_grounding"])
        out["per_au_reference"] = T.per_au_detection("reference", root)
        print_per_au("Per-AU matched-Reference F1", out["per_au_reference"])
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nsaved {args.json}")
