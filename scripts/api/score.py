"""Convert downloaded API outputs into standard FACS-Bench result files.

    python scripts/api/score.py --provider gemini --model gemini-3.5-flash
    python scripts/api/score.py --provider openai --model gpt-5.4-mini

Reads <api-dir>/labels.jsonl and <api-dir>/outputs/<provider>/*.out.jsonl and
writes knowledge/, grounding/, solo/, reference/ and mismatched/ result files for
`--model` under the results directory, where scripts/make_tables.py picks them up.
"""

import argparse
from pathlib import Path

from facs_bench.api.convert import convert, load_labels, read_outputs
from facs_bench.paths import results_dir

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=["openai", "gemini"])
    ap.add_argument("--model", required=True, help="model key for the result files, "
                    "e.g. gemini-3.5-flash or gpt-5.4-mini")
    ap.add_argument("--api-dir", default=None, help="default: <results>/api "
                    "(must match the --out-dir of build_requests.py)")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()

    api_dir = Path(args.api_dir) if args.api_dir else results_dir(args.results_dir) / "api"
    outputs = read_outputs(api_dir / "outputs" / args.provider, args.provider)
    if not outputs:
        raise SystemExit(f"no outputs under {api_dir / 'outputs' / args.provider}")
    convert(load_labels(api_dir / "labels.jsonl"), outputs, args.model, root=args.results_dir)
