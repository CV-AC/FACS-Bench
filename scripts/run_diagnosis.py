"""FACS-Bench four-dimensional diagnosis of one open-source VLM — single entry point.

    python scripts/run_diagnosis.py --model qwen2.5-vl-7b

runs, on the test split of both activation regimes,

    Knowledge   text-only FACS multiple-choice questions            (accuracy)
    Grounding   pick the AU's region among four labelled boxes      (accuracy)
    Reference   Solo and matched-Reference AU detection             (mean per-AU F1)
    Readout     linear probe on frozen features vs. native answer   (gap Δ)

and prints the model's capability profile (its row of Table 1). The checkpoint is
loaded once for Knowledge / Grounding / Reference and once more, as a frozen
feature extractor, for Readout. Finished parts are skipped, so the command can be
re-run after an interruption.

Options
    --dimensions knowledge grounding reference readout   subset to run (default: all four)
    --mismatched       also run the mismatched-reference control of the Reference diagnosis
    --limit N          only the first N test samples per regime: a pipeline check, not a
                       score (the files are ordered by AU, so small N covers AU1 only;
                       Readout is skipped because its probes need the full training split)
    --results-dir DIR  where outputs go (default: ./results)

Requirements: `pip install -e .`, one GPU, and the image LMDBs under
$FACS_BENCH_DATASET_ROOT (README, "Preparing the images"). Knowledge alone needs no images.
"""

import argparse
import json
import sys
from pathlib import Path

from facs_bench.constants import REGIME_NAMES
from facs_bench.io import (
    detection_path, feature_path, find_result, grounding_path, knowledge_path, probe_dir,
)
from facs_bench.models import OPEN_MODELS, display_name
from facs_bench.paths import LMDB_PATHS, benchmark_json

DIMENSIONS = ["knowledge", "grounding", "reference", "readout"]


def check_datasets() -> None:
    missing = [p for p in LMDB_PATHS.values() if not Path(p).exists()]
    if missing:
        sys.exit("Image data not found:\n  " + "\n  ".join(missing) +
                 "\nSet FACS_BENCH_DATASET_ROOT to the directory holding disfa/, bp4d/ and "
                 "bp4dplus/ (see \"Preparing the images\" in the README).")


def run_generation_tasks(model: str, dims: list[str], conditions: list[str], root, limit) -> None:
    """Knowledge, Grounding and Solo / Reference with ONE loaded checkpoint."""
    from facs_bench.tasks.detection import DetectionEvaluator
    from facs_bench.tasks.grounding import GroundingEvaluator
    from facs_bench.tasks.knowledge import KnowledgeEvaluator
    from facs_bench.vlm import VLM

    todo_know = "knowledge" in dims and not knowledge_path(model, root=root).exists()
    todo_ground = [r for r in REGIME_NAMES
                   if "grounding" in dims and not grounding_path(model, r, root=root).exists()]
    todo_det = [(r, c) for r in REGIME_NAMES for c in conditions
                if "reference" in dims and not detection_path(c, model, r, root=root).exists()]
    if not (todo_know or todo_ground or todo_det):
        print("[skip] Knowledge / Grounding / Reference outputs already exist")
        return

    vlm = VLM(model)
    if todo_know:
        print(f"\n── Knowledge ── {model}")
        KnowledgeEvaluator(model, vlm=vlm).evaluate(str(knowledge_path(model, root=root)))
    if todo_ground:
        grounding = GroundingEvaluator(model, limit=limit, vlm=vlm)
        for regime in todo_ground:
            print(f"\n── Grounding ── {model} | {regime}")
            grounding.evaluate(str(benchmark_json(regime, "test")),
                               str(grounding_path(model, regime, root=root)))
    if todo_det:
        detection = DetectionEvaluator(model, limit=limit, vlm=vlm)
        for regime, condition in todo_det:
            print(f"\n── Reference diagnosis ({condition}) ── {model} | {regime}")
            detection.evaluate(str(benchmark_json(regime, "test")), condition,
                               str(detection_path(condition, model, regime, root=root)))
    vlm.release()


def run_readout(model: str, root) -> None:
    from facs_bench.readout.probe import CDProbe, extract_features

    todo = [(r, s) for r in REGIME_NAMES for s in ("train", "test")
            if not feature_path(model, r, s, root).exists()]
    if todo:
        from facs_bench.readout.encoders import create_encoder
        print(f"\n── Readout: frozen visual features ── {model}")
        encoder = create_encoder(model)
        for regime, split in todo:
            extract_features(encoder, str(benchmark_json(regime, split)),
                             str(feature_path(model, regime, split, root)))
        del encoder

    for regime in REGIME_NAMES:
        out = probe_dir(model, root)
        if (out / f"{regime}_predictions.json").exists():
            continue
        print(f"\n── Readout: linear probes ── {model} | {regime}")
        probe = CDProbe()
        probe.train(str(feature_path(model, regime, "train", root)))
        probe.save(str(out / f"{regime}_probe.pkl"))
        test_cache = str(feature_path(model, regime, "test", root))
        json.dump(probe.evaluate(test_cache), open(out / f"{regime}_metrics.json", "w"), indent=2)
        json.dump({"model": model, "regime": regime, "reader": "linear_probe",
                   "records": probe.predict_records(test_cache)},
                  open(out / f"{regime}_predictions.json", "w"))


def print_profile(model: str, root, limited: bool) -> None:
    from facs_bench.tables import reference_table, table1

    row = table1(root, [model]).get(model)
    if row is None:
        print("no results yet")
        return
    f = lambda x, signed=False: "    –" if x is None else (f"{x:+.2f}" if signed else f"{x:.2f}")
    W = 62
    print(f"\n{'=' * W}\n FACS-Bench diagnosis: {display_name(model)}"
          + f"\n{'=' * W}")
    if limited:
        print(" PARTIAL RUN (--limit): only the first pairs of each regime, i.e. the first\n"
              " AU(s) in file order. A pipeline check, not a benchmark score.")
    print(f" {'':<32}{'Subtle':>12}{'Salient':>12}")
    print(f" {'Solo            F1 (%)':<32}{f(row['solo_subtle']):>12}{f(row['solo_salient']):>12}")
    print(f" {'Knowledge       acc. (%)':<32}{f(row['knowledge']):>18}")
    print(f" {'Grounding       acc. (%)':<32}{f(row['grounding_subtle']):>12}{f(row['grounding_salient']):>12}")
    print(f" {'Reference       F1 (%)':<32}{f(row['reference_subtle']):>12}{f(row['reference_salient']):>12}")
    ref = reference_table(root, [model]).get(model, {})
    d = lambda regime, key: f(ref.get(regime, {}).get(key), True)
    print(f" {'  matched − Solo':<32}{d('subtle', 'd_matched'):>12}{d('salient', 'd_matched'):>12}")
    if any(ref.get(r, {}).get("mismatched") is not None for r in REGIME_NAMES):
        print(f" {'  mismatched − Solo':<32}{d('subtle', 'd_mismatched'):>12}{d('salient', 'd_mismatched'):>12}")
    print(f" {'Readout         Δ ×100':<32}{f(row['readout_subtle'], True):>12}{f(row['readout_salient'], True):>12}")
    print("=" * W)
    print(" chance: Knowledge / Grounding 25.00; an always-yes detector has F1 40.00")
    print(f" outputs: {Path(root or 'results').resolve()}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=OPEN_MODELS)
    ap.add_argument("--dimensions", nargs="+", default=DIMENSIONS, choices=DIMENSIONS)
    ap.add_argument("--mismatched", action="store_true",
                    help="also run the mismatched-reference control")
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N test samples per regime (quick check)")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()

    dims = list(args.dimensions)
    if args.limit and "readout" in dims:
        print("[note] --limit: Readout skipped (its probes need the full training split)")
        dims.remove("readout")
    if set(dims) - {"knowledge"}:
        check_datasets()

    conditions = ["solo", "reference"] + (["mismatched"] if args.mismatched else [])
    if "readout" in dims and "reference" not in dims and \
            not all(find_result(detection_path("reference", args.model, r, root=args.results_dir))
                    for r in REGIME_NAMES):
        sys.exit("Readout compares the probe with the model's Reference answers: "
                 "run it together with the `reference` dimension.")

    run_generation_tasks(args.model, dims, conditions, args.results_dir, args.limit)
    if "readout" in dims:
        run_readout(args.model, args.results_dir)
    print_profile(args.model, args.results_dir, limited=bool(args.limit))
