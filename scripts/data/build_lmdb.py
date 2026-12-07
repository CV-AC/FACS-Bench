"""Pack preprocessed face crops into the single-file LMDB that FACS-Bench reads.

FACS-Bench does not redistribute DISFA / BP4D / BP4D+. After obtaining a dataset
and aligning its frames to 224 x 224 face crops (scripts/data/preprocess_faces.py),
arrange the JPEG files so that their path relative to `--frames-dir` equals the frame key used by the benchmark,

    DISFA :  <subject>/<frame_idx>.jpg            e.g. SN001/0.jpg     (0-indexed)
    BP4D  :  <subject>/<task>/<frame_no>.jpg      e.g. F001/T1/2440.jpg
    BP4D+ :  <subject>/<task>/<frame_no>.jpg      e.g. F001/T1/1204.jpg

and run

    python scripts/data/build_lmdb.py --frames-dir /path/to/disfa_crops --dataset disfa

which writes $FACS_BENCH_DATASET_ROOT/<dataset>/images.lmdb. With `--only-benchmark`
only the frames referenced by the benchmark manifests are packed (much smaller),
and missing frames are reported.
"""

import argparse
import json
from pathlib import Path

import lmdb
from tqdm import tqdm

from facs_bench.constants import DATASETS, REGIME_NAMES, SPLITS
from facs_bench.paths import LMDB_PATHS, benchmark_json


def benchmark_keys(dataset: str) -> set[str]:
    keys = set()
    for regime in REGIME_NAMES:
        for split in SPLITS:
            for s in json.load(open(benchmark_json(regime, split)))["samples"]:
                if s["dataset"] == dataset:
                    keys.update((s["frame_key"], s["neutral_frame_key"]))
    return keys


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--only-benchmark", action="store_true")
    ap.add_argument("--map-size-gb", type=float, default=64)
    args = ap.parse_args()

    root = Path(args.frames_dir)
    if args.only_benchmark:
        keys = sorted(benchmark_keys(args.dataset))
        missing = [k for k in keys if not (root / k).exists()]
        if missing:
            print(f"[warn] {len(missing)} benchmark frames not found, e.g. {missing[:3]}")
        keys = [k for k in keys if (root / k).exists()]
    else:
        keys = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.jpg"))

    out = Path(LMDB_PATHS[args.dataset])
    out.parent.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(out), subdir=False, map_size=int(args.map_size_gb * 1024 ** 3))
    with env.begin(write=True) as txn:
        for k in tqdm(keys, desc=f"packing {args.dataset}"):
            txn.put(k.encode("utf-8"), (root / k).read_bytes())
    env.close()
    print(f"wrote {len(keys)} frames → {out}")
