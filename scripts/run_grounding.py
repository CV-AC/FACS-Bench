"""Grounding diagnosis: pick the AU's canonical region among four labelled boxes.

    python scripts/run_grounding.py --model qwen2.5-vl-7b              # Table 1 (w/ Def.)
    python scripts/run_grounding.py --model qwen2.5-vl-7b --no-def     # Table 3 (w/o Def.)
    python scripts/run_grounding.py --model all

Outputs: <results>/grounding[_no_def]/<model>/<regime>.json
"""

import argparse
import subprocess
import sys

from facs_bench.constants import REGIME_NAMES
from facs_bench.io import grounding_path
from facs_bench.models import OPEN_MODELS
from facs_bench.paths import benchmark_json
from facs_bench.tasks.grounding import GroundingEvaluator

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=f"'all' or one of {OPEN_MODELS}")
    ap.add_argument("--regime", default="all", choices=REGIME_NAMES + ["all"])
    ap.add_argument("--no-def", action="store_true",
                    help="withhold the AU definition (bare AU code only)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N items (smoke test)")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()

    if args.model == "all":
        for m in OPEN_MODELS:
            cmd = [sys.executable, __file__] + sys.argv[1:]
            cmd[cmd.index("--model") + 1] = m
            print(f"\n{'=' * 60}\nGrounding | {m}\n{'=' * 60}")
            if subprocess.run(cmd).returncode != 0:
                print(f"[warn] {m} failed")
        sys.exit(0)

    if args.model not in OPEN_MODELS:
        sys.exit(f"Unknown model '{args.model}'. Available: {OPEN_MODELS}")
    regimes = REGIME_NAMES if args.regime == "all" else [args.regime]
    todo = [r for r in regimes
            if not grounding_path(args.model, r, not args.no_def, args.results_dir).exists()]
    if not todo:
        print(f"[skip] {args.model}: all requested outputs exist")
        sys.exit(0)
    evaluator = GroundingEvaluator(args.model, use_def=not args.no_def, limit=args.limit)
    for regime in todo:
        evaluator.evaluate(
            json_path=str(benchmark_json(regime, "test")),
            output_path=str(grounding_path(args.model, regime, not args.no_def, args.results_dir)),
        )
