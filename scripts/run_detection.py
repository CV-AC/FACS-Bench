"""Solo / Reference diagnosis for an open-source VLM (zero-shot AU detection).

    # Solo + matched Reference + mismatched Reference, both regimes (Table 1, Fig. 3)
    python scripts/run_detection.py --model qwen2.5-vl-7b

    # a single condition / regime
    python scripts/run_detection.py --model gemma-3-4b --conditions solo --regime subtle

    # "w/o Def." ablation (Table 3): only the bare AU code is given
    python scripts/run_detection.py --model qwen2.5-vl-7b --conditions solo reference --no-def

    # every open-source model of the paper, one subprocess per model
    python scripts/run_detection.py --model all

    # quick smoke test on the first 20 samples
    python scripts/run_detection.py --model qwen2.5-vl-7b --limit 20 --results-dir results_smoke

Outputs: <results>/{solo,reference,mismatched}[_no_def]/<model>/<regime>.json
Existing output files are skipped, so interrupted runs can simply be restarted.
"""

import argparse
import subprocess
import sys

from facs_bench.constants import REGIME_NAMES
from facs_bench.io import detection_path
from facs_bench.models import OPEN_MODELS
from facs_bench.paths import benchmark_json
from facs_bench.tasks.detection import CONDITIONS, DetectionEvaluator


def run_model(model: str, regimes: list[str], conditions: list[str], use_def: bool,
              root, limit) -> None:
    todo = [(r, c) for r in regimes for c in conditions
            if not detection_path(c, model, r, use_def, root).exists()]
    if not todo:
        print(f"[skip] {model}: all requested outputs exist")
        return
    evaluator = DetectionEvaluator(model, use_def=use_def, limit=limit)
    for regime, condition in todo:
        evaluator.evaluate(
            json_path=str(benchmark_json(regime, "test")),
            condition=condition,
            output_path=str(detection_path(condition, model, regime, use_def, root)),
        )
    evaluator.vlm.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=f"'all' or one of {OPEN_MODELS}")
    ap.add_argument("--regime", default="all", choices=REGIME_NAMES + ["all"])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--no-def", action="store_true",
                    help="withhold the AU definition (bare AU code only)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N samples (smoke test)")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()

    if args.model == "all":
        # one subprocess per model so GPU memory is fully released in between
        for m in OPEN_MODELS:
            cmd = [sys.executable, __file__] + sys.argv[1:]
            cmd[cmd.index("--model") + 1] = m
            print(f"\n{'=' * 60}\n{m}\n{'=' * 60}")
            if subprocess.run(cmd).returncode != 0:
                print(f"[warn] {m} failed")
    else:
        if args.model not in OPEN_MODELS:
            sys.exit(f"Unknown model '{args.model}'. Available: {OPEN_MODELS}")
        regimes = REGIME_NAMES if args.regime == "all" else [args.regime]
        run_model(args.model, regimes, args.conditions, not args.no_def,
                  args.results_dir, args.limit)
