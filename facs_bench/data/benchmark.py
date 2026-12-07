"""Loading the FACS-Bench manifests.

The released manifests identify every frame by `dataset` + `frame_key` only.
`load_benchmark()` attaches the LMDB path of the corresponding source dataset
(resolved from $FACS_BENCH_DATASET_ROOT) so that downstream code can read images.
Manifests that already carry `lmdb_path` (e.g. an external test set you package
yourself) are left untouched.
"""

import io
import json
from pathlib import Path

from PIL import Image

from facs_bench.paths import DATA_DIR, LANDMARK_BOXES_JSON, LMDB_PATHS, benchmark_json


def attach_paths(samples: list[dict]) -> list[dict]:
    for s in samples:
        if "lmdb_path" not in s:
            s["lmdb_path"] = LMDB_PATHS[s["dataset"]]
        if "neutral_lmdb_path" not in s:
            s["neutral_lmdb_path"] = s["lmdb_path"]
    return samples


def load_benchmark_file(json_path: "str | Path") -> dict:
    """Load a benchmark-style JSON ({"meta": ..., "samples": [...]}) and attach paths."""
    with open(json_path) as f:
        data = json.load(f)
    attach_paths(data["samples"])
    meta = data.setdefault("meta", {})
    meta.setdefault("regime", Path(json_path).stem.rsplit("_", 1)[0])
    meta.setdefault("split", "test")
    return data


def load_benchmark(regime: str, split: str = "test") -> dict:
    """Load data/benchmark/{regime}_{split}.json (regime: 'subtle' | 'salient')."""
    return load_benchmark_file(benchmark_json(regime, split))


def frame_id(sample: dict, neutral: bool = False) -> str:
    """Key of a frame in the landmark cache: '<dataset>::<frame_key>'."""
    return f"{sample['dataset']}::{sample['neutral_frame_key' if neutral else 'frame_key']}"


def load_mismatched_references(regime: str) -> dict:
    """{sample_id: {"donor_subject", "neutral_frame_key"}} — fixed across models."""
    path = DATA_DIR / f"mismatched_reference_{regime}.json"
    with open(path) as f:
        return json.load(f)["items"]


def load_grounding_options(regime: str) -> dict:
    """{sample_id: {"options": {"A": au, ...}, "answer": letter}} — fixed across models."""
    path = DATA_DIR / f"grounding_options_{regime}.json"
    with open(path) as f:
        return json.load(f)["items"]


def load_landmark_boxes(path: "str | Path | None" = None) -> tuple[dict, set]:
    """Return ({frame_id: {au: [x1, y1, x2, y2]}}, failed_frame_ids)."""
    with open(path or LANDMARK_BOXES_JSON) as f:
        raw = json.load(f)
    return raw["boxes"], set(raw.get("meta", {}).get("failed_keys", []))


class ImageStore:
    """Read RGB frames from the single-file LMDBs, keeping environments open."""

    def __init__(self):
        self._envs: dict = {}

    def read(self, lmdb_path: str, key: str) -> Image.Image:
        import lmdb

        if lmdb_path not in self._envs:
            if not Path(lmdb_path).exists():
                raise FileNotFoundError(
                    f"{lmdb_path} not found. Set FACS_BENCH_DATASET_ROOT to the directory "
                    "holding disfa/, bp4d/ and bp4dplus/ (see \"Preparing the images\" in the README)."
                )
            self._envs[lmdb_path] = lmdb.open(
                lmdb_path, subdir=False, readonly=True,
                lock=False, readahead=False, meminit=False,
            )
        with self._envs[lmdb_path].begin(write=False) as txn:
            buf = txn.get(key.encode())
        if buf is None:
            raise KeyError(f"{key} not found in {lmdb_path}")
        return Image.open(io.BytesIO(buf)).convert("RGB")

    def target(self, sample: dict) -> Image.Image:
        return self.read(sample["lmdb_path"], sample["frame_key"])

    def neutral(self, sample: dict) -> Image.Image:
        return self.read(sample["neutral_lmdb_path"], sample["neutral_frame_key"])

    def close(self) -> None:
        for env in self._envs.values():
            env.close()
        self._envs.clear()
