"""Rebuild the FACS-Bench manifests from the source datasets.

    python scripts/data/build_benchmark.py --out /tmp/facs_bench_rebuilt
    python scripts/data/build_benchmark.py --out /tmp/facs_bench_rebuilt --check

Writes {subtle,salient}_{train,test}.json + stats.json. Sampling is deterministic
(seed 42), so the output is identical to the released files in data/benchmark/;
`--check` verifies exactly that. Requires the source datasets (see the README).
"""

import argparse
import json
import sys
from pathlib import Path

from facs_bench.constants import REGIME_NAMES, SPLITS
from facs_bench.data.sampler import BenchmarkSampler
from facs_bench.paths import DATA_DIR, NEUTRAL_FRAMES_JSON


def check(out_dir: Path) -> bool:
    ok = True
    for regime in REGIME_NAMES:
        for split in SPLITS:
            name = f"{regime}_{split}.json"
            new = json.load(open(out_dir / name))["samples"]
            ref = json.load(open(DATA_DIR / name))["samples"]
            same = new == ref
            ok &= same
            print(f"  {name:<22} rebuilt={len(new):>6}  released={len(ref):>6}  "
                  f"{'IDENTICAL' if same else 'DIFFERENT'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output directory for the rebuilt manifests")
    ap.add_argument("--neutral-json", default=str(NEUTRAL_FRAMES_JSON))
    ap.add_argument("--check", action="store_true",
                    help="compare the rebuilt manifests against the released ones")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if out_dir.resolve() == DATA_DIR.resolve():
        sys.exit("Refusing to overwrite the released manifests; choose another --out.")

    sampler = BenchmarkSampler(
        max_pos_per_au=180,       # train: at most 180 positives per AU per regime
        max_pos_per_au_test=45,   # test:  at most 45 positives per AU per regime
        max_pos_per_subj=50,
        pos_neg_ratio=1 / 3,
        min_gap=5,
        seed=42,
    )
    sampler.build_all(output_dir=str(out_dir), neutral_json=args.neutral_json)

    if args.check:
        print("\nComparison with the released manifests:")
        sys.exit(0 if check(out_dir) else 1)
