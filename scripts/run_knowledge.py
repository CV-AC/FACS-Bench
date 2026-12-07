"""Knowledge diagnosis: text-only FACS multiple-choice questions (no image).

    python scripts/run_knowledge.py --model qwen2.5-vl-7b                 # Table 1
    python scripts/run_knowledge.py --model qwen2.5-vl-7b --mode muscle   # appendix, muscle vocabulary
    python scripts/run_knowledge.py --model qwen2.5-vl-7b --mode region   # Table 3, w/ Def.
    python scripts/run_knowledge.py --model all

Outputs: <results>/knowledge/{description,muscle,with_def}/<model>.json
"""

import argparse
import subprocess
import sys

from facs_bench.io import knowledge_path
from facs_bench.models import OPEN_MODELS
from facs_bench.tasks.knowledge import KnowledgeEvaluator

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=f"'all' or one of {OPEN_MODELS}")
    ap.add_argument("--mode", default="description", choices=["description", "muscle", "region"])
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.model == "all":
        for m in OPEN_MODELS:
            cmd = [sys.executable, __file__] + sys.argv[1:]
            cmd[cmd.index("--model") + 1] = m
            print(f"\n{'=' * 60}\nKnowledge | {m}\n{'=' * 60}")
            if subprocess.run(cmd).returncode != 0:
                print(f"[warn] {m} failed")
        sys.exit(0)

    if args.model not in OPEN_MODELS:
        sys.exit(f"Unknown model '{args.model}'. Available: {OPEN_MODELS}")
    out = knowledge_path(args.model, args.mode, args.mode == "region", root=args.results_dir)
    if out.exists() and not args.force:
        print(f"[skip] {out} exists")
    else:
        KnowledgeEvaluator(args.model, mode=args.mode).evaluate(str(out))
