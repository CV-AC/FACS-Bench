"""Readout diagnosis: linear probes on frozen visual features vs. native answers.

    # 1. extract frozen visual features of every (target, neutral) pair   [GPU]
    python scripts/run_readout.py extract --model qwen2.5-vl-7b
    # 2. fit one logistic-regression probe per AU, evaluate on the test split [CPU]
    python scripts/run_readout.py probe --model qwen2.5-vl-7b
    # 3. readout gap of every model that has Reference outputs + probe predictions [CPU]
    python scripts/run_readout.py gap

`--model all` loops over the 15 open-source models (one subprocess per model for
`extract`). Step 3 reproduces the Readout columns of Table 1; it needs the Reference
outputs of scripts/run_detection.py.

Outputs: <results>/readout/features/<model>/<regime>_<split>.npz
         <results>/readout/probes/<model>/<regime>_{probe.pkl,metrics.json,predictions.json}
         <results>/readout/gap_table.json
"""

import argparse
import json
import subprocess
import sys

from facs_bench.constants import BENCHMARK_AUS, REGIME_NAMES
from facs_bench.io import feature_path, probe_dir
from facs_bench.models import OPEN_MODELS
from facs_bench.paths import benchmark_json


def cmd_extract(model: str, regimes: list[str], root) -> None:
    from facs_bench.readout.encoders import create_encoder
    from facs_bench.readout.probe import extract_features

    todo = [(r, s) for r in regimes for s in ("train", "test")
            if not feature_path(model, r, s, root).exists()]
    if not todo:
        print(f"[skip] {model}: features exist")
        return
    encoder = create_encoder(model)
    for regime, split in todo:
        extract_features(encoder, str(benchmark_json(regime, split)),
                         str(feature_path(model, regime, split, root)))


def cmd_probe(model: str, regimes: list[str], root) -> None:
    from facs_bench.readout.probe import CDProbe

    for regime in regimes:
        train_cache = feature_path(model, regime, "train", root)
        test_cache = feature_path(model, regime, "test", root)
        if not (train_cache.exists() and test_cache.exists()):
            print(f"[skip] {model} {regime}: run `extract` first")
            continue
        out = probe_dir(model, root)
        probe = CDProbe()
        probe.train(str(train_cache))
        probe.save(str(out / f"{regime}_probe.pkl"))
        metrics = probe.evaluate(str(test_cache))
        json.dump(metrics, open(out / f"{regime}_metrics.json", "w"), indent=2)
        json.dump({"model": model, "regime": regime, "reader": "linear_probe",
                   "records": probe.predict_records(str(test_cache))},
                  open(out / f"{regime}_predictions.json", "w"))
        print(f"\nLinear probe | {model} | {regime}")
        for au in BENCHMARK_AUS:
            if au in metrics["per_au"]:
                print(f"  {au:<6} F1 = {metrics['per_au'][au]['f1']:.3f}")
        print(f"  {'Mean':<6} F1 = {metrics['mean_f1']:.3f}   → {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "probe", "gap"])
    ap.add_argument("--model", default="all", help=f"'all' or one of {OPEN_MODELS}")
    ap.add_argument("--regime", default="all", choices=REGIME_NAMES + ["all"])
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()
    regimes = REGIME_NAMES if args.regime == "all" else [args.regime]

    if args.cmd == "gap":
        from facs_bench.readout.gap_table import build
        build(root=args.results_dir, models=None if args.model == "all" else [args.model])
        sys.exit(0)

    if args.model == "all" and args.cmd == "extract":
        for m in OPEN_MODELS:
            cmd = [sys.executable, __file__, "extract", "--model", m, "--regime", args.regime]
            if args.results_dir:
                cmd += ["--results-dir", args.results_dir]
            print(f"\n{'=' * 60}\nextract | {m}\n{'=' * 60}")
            if subprocess.run(cmd).returncode != 0:
                print(f"[warn] {m} failed")
        sys.exit(0)

    models = OPEN_MODELS if args.model == "all" else [args.model]
    for m in models:
        if m not in OPEN_MODELS:
            sys.exit(f"Unknown model '{m}'. Available: {OPEN_MODELS}")
        (cmd_extract if args.cmd == "extract" else cmd_probe)(m, regimes, args.results_dir)
