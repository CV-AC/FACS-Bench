"""Reference baselines (Table 2 and the supervised references of Figs. 4-5).

    python scripts/run_baselines.py trivial                         # All-YES / All-NO / Random
    python scripts/run_baselines.py cnn --arch resnet50 --regime subtle     [GPU]
    python scripts/run_baselines.py cnn --arch swin_b   --regime salient    [GPU]
    python scripts/run_baselines.py stability                       # probe refits (Table XII)

OpenFace and LibreFace (Table 2) are third-party toolkits run with their own
released models; they are not part of this repository.
"""

import argparse

from facs_bench.constants import REGIME_NAMES
from facs_bench.models import OPEN_MODELS
from facs_bench.paths import results_dir

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["trivial", "cnn", "stability"])
    ap.add_argument("--arch", choices=["resnet50", "swin_b"])
    ap.add_argument("--regime", default="all", choices=REGIME_NAMES + ["all"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()
    regimes = REGIME_NAMES if args.regime == "all" else [args.regime]

    if args.cmd == "trivial":
        from facs_bench.baselines.trivial import BASELINES, evaluate_trivial
        for regime in regimes:
            for b in BASELINES:
                evaluate_trivial(b, regime, str(results_dir(args.results_dir) / "baselines" / regime
                                                / "trivial" / f"{b}.json"))
    elif args.cmd == "cnn":
        if not args.arch:
            ap.error("--arch is required for cnn")
        from facs_bench.baselines.cnn import train
        for regime in regimes:
            train(args.arch, regime, epochs=args.epochs, seed=args.seed, root=args.results_dir)
    else:
        from facs_bench.readout.stability import run
        run(OPEN_MODELS, root=args.results_dir)
