"""Label-efficiency study (Fig. 5): depth-ladder features + few-label probes.

    # 1. cache per-layer image-token features of every frame              [GPU]
    python scripts/run_label_efficiency.py extract --model qwen2.5-vl-7b
    # 2. per-layer full-data probe (selects each model's best layer)        [CPU]
    python scripts/run_label_efficiency.py ladder  --model qwen2.5-vl-7b
    # 3. few-label curves of all models that have a ladder                  [CPU]
    python scripts/run_label_efficiency.py curves

Models of Fig. 5: internvl3.5-{8b,14b,38b}, qwen2.5-vl-{7b,32b,72b}, qwen3-vl-8b.
"""

import argparse

from facs_bench.constants import REGIME_NAMES
from facs_bench.models import OPEN_MODELS

FIG5_MODELS = ["internvl3.5-8b", "internvl3.5-14b", "internvl3.5-38b",
               "qwen2.5-vl-7b", "qwen2.5-vl-32b", "qwen2.5-vl-72b", "qwen3-vl-8b"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "ladder", "curves"])
    ap.add_argument("--model", default=None, choices=OPEN_MODELS)
    ap.add_argument("--regime", default="all", choices=REGIME_NAMES + ["all"])
    ap.add_argument("--n-layers", type=int, default=7)
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()
    regimes = REGIME_NAMES if args.regime == "all" else [args.regime]

    if args.cmd == "curves":
        from facs_bench.readout.label_efficiency import run
        run([args.model] if args.model else FIG5_MODELS, root=args.results_dir)
    else:
        if not args.model:
            ap.error("--model is required for extract / ladder")
        from facs_bench.readout import layer_probe
        if args.cmd == "extract":
            layer_probe.extract(args.model, regimes, args.n_layers, root=args.results_dir)
        else:
            for regime in regimes:
                layer_probe.ladder(args.model, regime, root=args.results_dir)
