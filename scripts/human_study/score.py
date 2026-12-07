"""Score systems on the human-study subset (Table 4 and the per-AU appendix table).

    python scripts/human_study/score.py --results-dir outputs/paper
    python scripts/human_study/score.py --files my_annotator.jsonl results/human_study/qwen3.6-27b.jsonl

Scores every `*.jsonl` under <results>/human_study/ (or the given files). A file
holds one line per trial: {"trial_id", "raw_text" | "response", "elapsed_ms"};
annotation files are exported by `python -m facs_bench.human.server --export`.
"""

import argparse
from pathlib import Path

from facs_bench.constants import BENCHMARK_AUS, REGIME_NAMES
from facs_bench.human.study import load_predictions, score
from facs_bench.models import display_name
from facs_bench.paths import results_dir

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--files", nargs="+", default=None)
    ap.add_argument("--per-au", action="store_true")
    args = ap.parse_args()

    files = ([Path(f) for f in args.files] if args.files
             else sorted((results_dir(args.results_dir) / "human_study").glob("*.jsonl")))
    scores = {f.stem: score(load_predictions(f)) for f in files}

    print(f"\n{'system':<22}{'Subtle F1':>10}{'Salient F1':>11}{'mean time':>11}{'median':>9}"
          f"{'pooled F1 [95% CI] subtle':>30}{'salient':>24}")
    for name, s in scores.items():
        t = s["time_s"]
        pooled = "".join(
            f"{s[r]['pooled_f1']:>10.2f} [{s[r]['pooled_ci'][0]:5.1f}, {s[r]['pooled_ci'][1]:5.1f}]   "
            for r in REGIME_NAMES)
        print(f"{display_name(name):<22}{s['subtle']['macro_f1']:>10.2f}{s['salient']['macro_f1']:>11.2f}"
              + (f"{t['mean']:>10.2f}s{t['median']:>8.2f}s" if t else f"{'–':>11}{'–':>9}")
              + f"   {pooled}")
    if args.per_au:
        for regime in REGIME_NAMES:
            print(f"\nPer-AU F1 — {regime}")
            print(f"{'system':<22}" + "".join(f"{au:>7}" for au in BENCHMARK_AUS))
            for name, s in scores.items():
                print(f"{display_name(name):<22}"
                      + "".join(f"{s[regime]['per_au'].get(au, float('nan')):>7.1f}" for au in BENCHMARK_AUS))
