"""Filesystem locations. Everything is overridable through environment variables.

FACS_BENCH_DATASET_ROOT   root of the source datasets (DISFA / BP4D / BP4D+), which
                          are NOT redistributed with FACS-Bench (default: ./datasets)
FACS_BENCH_DATA_DIR       benchmark manifests (default: <repo>/data/benchmark)
FACS_BENCH_RESULTS_DIR    where runs write / aggregation scripts read (default: ./results)
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = Path(os.environ.get("FACS_BENCH_DATASET_ROOT", "datasets"))
DATA_DIR = Path(os.environ.get("FACS_BENCH_DATA_DIR", REPO_ROOT / "data" / "benchmark"))
RESULTS_DIR = Path(os.environ.get("FACS_BENCH_RESULTS_DIR", "results"))

# Each dataset's frames live in ONE single-file LMDB (opened with subdir=False).
# Key formats (values are JPEG bytes of 224x224 face crops):
#   DISFA : "{subject}/{frame_idx}.jpg"          e.g. "SN001/0.jpg"   (0-indexed)
#   BP4D  : "{subject}/{task}/{frame_no}.jpg"    e.g. "F001/T1/2440.jpg"
#   BP4D+ : "{subject}/{task}/{frame_no}.jpg"    e.g. "F001/T1/1204.jpg"
LMDB_PATHS = {
    "disfa":    str(DATASET_ROOT / "disfa" / "images.lmdb"),
    "bp4d":     str(DATASET_ROOT / "bp4d" / "images.lmdb"),
    "bp4dplus": str(DATASET_ROOT / "bp4dplus" / "images.lmdb"),
}

# Native intensity annotations (see facs_bench/data/annotation_loader.py for formats).
ANNOTATION_PATHS = {
    "disfa":    str(DATASET_ROOT / "disfa" / "labels"),
    "bp4d":     str(DATASET_ROOT / "bp4d" / "labels" / "intensity.csv"),
    "bp4dplus": str(DATASET_ROOT / "bp4dplus" / "AU_INT"),
}

NEUTRAL_FRAMES_JSON = DATA_DIR / "neutral_frames.json"
LANDMARK_BOXES_JSON = DATA_DIR / "landmark_boxes.json"


def benchmark_json(regime: str, split: str) -> Path:
    """data/benchmark/{subtle,salient}_{train,test}.json"""
    return DATA_DIR / f"{regime}_{split}.json"


def results_dir(override: "str | os.PathLike | None" = None) -> Path:
    return Path(override) if override is not None else RESULTS_DIR
