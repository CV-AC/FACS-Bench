"""Subject-bootstrap confidence intervals for Solo and matched Reference (appendix Table X).

    python scripts/run_uncertainty.py --results-dir outputs/paper
    python scripts/run_uncertainty.py --results-dir outputs/paper --models qwen2.5-vl-7b --n-boot 2000
"""

import argparse
import json

from facs_bench.constants import REGIME_NAMES
from facs_bench.data.benchmark import load_benchmark
from facs_bench.io import detection_path, load_result
from facs_bench.models import ALL_MODELS, display_name
from facs_bench.paths import results_dir
from facs_bench.uncertainty import N_BOOT, bootstrap_f1, paired_bootstrap

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    out = {}
    for regime in REGIME_NAMES:
        by_id = {s["sample_id"]: s for s in load_benchmark(regime)["samples"]}
        print(f"\n{regime.upper()} — macro per-AU F1 (%) with 95% CI, dataset-stratified "
              f"subject bootstrap, {args.n_boot} replicates")
        print(f"{'model':<18}{'Solo':^26}{'Reference':^26}{'Δref = Ref − Solo':^26}")
        for m in args.models:
            solo = load_result(detection_path("solo", m, regime, root=args.results_dir))
            ref = load_result(detection_path("reference", m, regime, root=args.results_dir))
            if solo is None or ref is None:
                continue
            a = bootstrap_f1(solo["records"], by_id, args.n_boot)
            b = bootstrap_f1(ref["records"], by_id, args.n_boot)
            d = paired_bootstrap(ref["records"], solo["records"], by_id, args.n_boot)
            out.setdefault(m, {})[regime] = {"solo": a, "reference": b, "delta": d}
            fmt = lambda v, k: f"{v[k]:6.2f} [{v['ci_low']:6.2f}, {v['ci_high']:6.2f}]"
            print(f"{display_name(m):<18}{fmt(a, 'f1'):^26}{fmt(b, 'f1'):^26}{fmt(d, 'diff'):^26}")

    path = results_dir(args.results_dir) / "uncertainty_solo_reference.json"
    json.dump(out, open(path, "w"), indent=2)
    print(f"\nsaved {path}")
