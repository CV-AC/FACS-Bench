"""Benchmark construction: sample image-AU pairs from DISFA / BP4D / BP4D+.

The sampler is fully deterministic given the source data (one numpy Generator,
seed 42, consumed in a fixed order), so re-running it reproduces the released
manifests in data/benchmark/ exactly. Image paths are NOT stored in the manifests;
they are resolved at load time from `dataset` + $FACS_BENCH_DATASET_ROOT.
"""

import json
import numpy as np
import pandas as pd
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm

from facs_bench.constants import (
    AU_SOURCES, BENCHMARK_AUS, FACS_LEVEL, REGIME_NAMES, REGIMES, SUBJECT_SPLITS,
)
from facs_bench.data.annotation_loader import AnnotationLoader
from facs_bench.data.lmdb_reader import LMDBReader
from facs_bench.data.neutral_finder import NeutralFinder
from facs_bench.paths import ANNOTATION_PATHS, LMDB_PATHS


class BenchmarkSampler:
    """
    Build the 4 benchmark JSON files ({subtle, salient} × {train, test}).

    Sampling parameters:
      max_pos_per_au      — positive cap per AU per regime for train split
      max_pos_per_au_test — positive cap per AU per regime for test split
                            (default = max_pos_per_au // 4 → ~80:20 ratio)
      max_pos_per_subj    — per-subject cap to avoid single-subject dominance
      pos_neg_ratio       — positive / negative ratio (e.g. 1/3 → 3× more negatives)
      min_gap             — minimum frame gap to reduce temporal redundancy
    """

    def __init__(
        self,
        max_pos_per_au: int = 180,
        max_pos_per_au_test: int = None,
        max_pos_per_subj: int = 50,
        pos_neg_ratio: float = 1 / 3,
        min_gap: int = 5,
        seed: int = 42,
    ):
        self.max_pos_per_au = max_pos_per_au
        self.max_pos_per_au_test = max_pos_per_au_test if max_pos_per_au_test is not None else max_pos_per_au // 4
        self.max_pos_per_subj = max_pos_per_subj
        self.pos_neg_ratio = pos_neg_ratio
        self.min_gap = min_gap
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _gap_filter(self, indices: list[int]) -> list[int]:
        if not indices:
            return []
        indices = sorted(indices)
        filtered = [indices[0]]
        for idx in indices[1:]:
            if idx - filtered[-1] >= self.min_gap:
                filtered.append(idx)
        return filtered

    @staticmethod
    def _make_frame_key(dataset: str, subject_id: str, frame_ref, task_id: str = None) -> str:
        if dataset == "disfa":
            # frame_ref = lmdb_idx (0-indexed)
            return f"{subject_id}/{frame_ref}.jpg"
        else:
            # BP4D / BP4D+: frame_ref = FrameNo, task_id required
            return f"{subject_id}/{task_id}/{frame_ref}.jpg"

    @staticmethod
    def _make_sample_id(dataset, subject_id, au, regime, frame_key, label) -> str:
        suffix = "pos" if label == 1 else "neg"
        safe_key = frame_key.replace("/", "_").replace(".jpg", "")
        return f"{dataset}_{subject_id}_{au}_{regime}_{safe_key}_{suffix}"

    # ------------------------------------------------------------------ #
    #  Per-dataset, per-subject, per-AU sampling                          #
    # ------------------------------------------------------------------ #

    def _sample_disfa(
        self,
        subject_id: str,
        au_key: str,
        regime: str,
        split: str,
        neutral_key: str,
        disfa_df: pd.DataFrame,  # indexed by lmdb_idx, AU columns
        lmdb_reader: LMDBReader,
    ) -> list[dict]:
        col = AnnotationLoader.au_to_column("disfa", au_key)
        if col not in disfa_df.columns:
            return []

        proto = REGIMES[regime]
        intens = disfa_df[col]

        pos_idx = intens[intens.between(proto["intensity_min"], proto["intensity_max"])].index.tolist()
        neg_idx = intens[intens == 0].index.tolist()

        pos_idx = self._gap_filter(pos_idx)
        neg_idx = self._gap_filter(neg_idx)

        n_pos = min(len(pos_idx), self.max_pos_per_subj)
        if n_pos == 0:
            return []
        pos_idx = list(self.rng.choice(pos_idx, size=n_pos, replace=False))

        n_neg = min(len(neg_idx), round(n_pos / self.pos_neg_ratio))
        neg_idx = list(self.rng.choice(neg_idx, size=n_neg, replace=False)) if neg_idx else []

        samples = []
        for idx, label in [(i, 1) for i in pos_idx] + [(i, 0) for i in neg_idx]:
            key = self._make_frame_key("disfa", subject_id, idx)
            if not lmdb_reader.key_exists(key):
                continue
            intensity_val = int(intens.loc[idx]) if label == 1 else 0
            samples.append({
                "sample_id": self._make_sample_id("disfa", subject_id, au_key, regime, key, label),
                "dataset": "disfa",
                "subject_id": subject_id,
                "frame_key": key,
                "neutral_frame_key": neutral_key,
                "au": au_key,
                "binary_label": label,
                "intensity": intensity_val,
                "facs_level": FACS_LEVEL[intensity_val],
                "regime": regime,
                "split": split,
            })
        return samples

    def _sample_bp4d(
        self,
        subject_id: str,
        au_key: str,
        regime: str,
        split: str,
        neutral_key: str,
        bp4d_subj_df: pd.DataFrame,  # columns: Video, FrameNo, Intensity
        lmdb_reader: LMDBReader,
    ) -> list[dict]:
        if bp4d_subj_df.empty:
            return []

        proto = REGIMES[regime]
        samples = []

        for task_id, task_df in bp4d_subj_df.groupby("Video"):
            intens = task_df.set_index("FrameNo")["Intensity"]

            pos_frames = intens[intens.between(proto["intensity_min"], proto["intensity_max"])].index.tolist()
            neg_frames = intens[intens == 0].index.tolist()

            pos_frames = self._gap_filter(pos_frames)
            neg_frames = self._gap_filter(neg_frames)

            n_pos = min(len(pos_frames), self.max_pos_per_subj)
            if n_pos == 0:
                continue
            pos_frames = list(self.rng.choice(pos_frames, size=n_pos, replace=False))

            n_neg = min(len(neg_frames), round(n_pos / self.pos_neg_ratio))
            neg_frames = list(self.rng.choice(neg_frames, size=n_neg, replace=False)) if neg_frames else []

            for frame_no, label in [(f, 1) for f in pos_frames] + [(f, 0) for f in neg_frames]:
                key = self._make_frame_key("bp4d", subject_id, frame_no, task_id)
                if not lmdb_reader.key_exists(key):
                    continue
                intensity_val = int(intens.loc[frame_no]) if label == 1 else 0
                samples.append({
                    "sample_id": self._make_sample_id("bp4d", subject_id, au_key, regime, key, label),
                    "dataset": "bp4d",
                    "subject_id": subject_id,
                    "frame_key": key,
                    "neutral_frame_key": neutral_key,
                    "au": au_key,
                    "binary_label": label,
                    "intensity": intensity_val,
                    "facs_level": FACS_LEVEL[intensity_val],
                    "regime": regime,
                    "split": split,
                })
        return samples

    def _sample_bp4dplus(
        self,
        subject_id: str,
        au_key: str,
        regime: str,
        split: str,
        neutral_key: str,
        task_dfs: dict[str, pd.DataFrame],  # {task_id: df(frame_no, intensity)}
        lmdb_reader: LMDBReader,
    ) -> list[dict]:
        if not task_dfs:
            return []

        proto = REGIMES[regime]
        samples = []

        for task_id, df in task_dfs.items():
            intens = df["intensity"]

            pos_frames = intens[intens.between(proto["intensity_min"], proto["intensity_max"])].index.tolist()
            neg_frames = intens[intens == 0].index.tolist()

            pos_frames = self._gap_filter(pos_frames)
            neg_frames = self._gap_filter(neg_frames)

            n_pos = min(len(pos_frames), self.max_pos_per_subj)
            if n_pos == 0:
                continue
            pos_frames = list(self.rng.choice(pos_frames, size=n_pos, replace=False))

            n_neg = min(len(neg_frames), round(n_pos / self.pos_neg_ratio))
            neg_frames = list(self.rng.choice(neg_frames, size=n_neg, replace=False)) if neg_frames else []

            for frame_no, label in [(f, 1) for f in pos_frames] + [(f, 0) for f in neg_frames]:
                key = self._make_frame_key("bp4dplus", subject_id, frame_no, task_id)
                if not lmdb_reader.key_exists(key):
                    continue
                intensity_val = int(intens.loc[frame_no]) if label == 1 else 0
                samples.append({
                    "sample_id": self._make_sample_id("bp4dplus", subject_id, au_key, regime, key, label),
                    "dataset": "bp4dplus",
                    "subject_id": subject_id,
                    "frame_key": key,
                    "neutral_frame_key": neutral_key,
                    "au": au_key,
                    "binary_label": label,
                    "intensity": intensity_val,
                    "facs_level": FACS_LEVEL[intensity_val],
                    "regime": regime,
                    "split": split,
                })
        return samples

    # ------------------------------------------------------------------ #
    #  AU-level cap (equalizer across AUs)                                #
    # ------------------------------------------------------------------ #

    def _apply_au_cap(self, samples: list[dict], split: str) -> list[dict]:
        """
        Cap positive samples per AU (different cap for train vs test), then rebalance negatives.
        """
        cap = self.max_pos_per_au if split == "train" else self.max_pos_per_au_test

        by_au_pos: dict[str, list] = defaultdict(list)
        by_au_neg: dict[str, list] = defaultdict(list)
        for s in samples:
            if s["binary_label"] == 1:
                by_au_pos[s["au"]].append(s)
            else:
                by_au_neg[s["au"]].append(s)

        final = []
        for au in BENCHMARK_AUS:
            pos = by_au_pos.get(au, [])
            neg = by_au_neg.get(au, [])

            if len(pos) > cap:
                pos = list(self.rng.choice(pos, size=cap, replace=False))

            n_neg_target = round(len(pos) / self.pos_neg_ratio)
            if len(neg) > n_neg_target:
                neg = list(self.rng.choice(neg, size=n_neg_target, replace=False))

            final.extend(pos)
            final.extend(neg)
        return final

    # ------------------------------------------------------------------ #
    #  Main build                                                          #
    # ------------------------------------------------------------------ #

    def build_all(self, output_dir: str, neutral_json: str) -> None:
        neutral_dict = NeutralFinder.load(neutral_json)
        loader = AnnotationLoader()

        readers = {
            "disfa":    LMDBReader(LMDB_PATHS["disfa"]),
            "bp4d":     LMDBReader(LMDB_PATHS["bp4d"]),
            "bp4dplus": LMDBReader(LMDB_PATHS["bp4dplus"]),
        }

        # Pre-cache DISFA annotations (each CSV read once, not 56× per subject)
        all_disfa = SUBJECT_SPLITS["disfa"]["train"] + SUBJECT_SPLITS["disfa"]["test"]
        disfa_cache: dict[str, pd.DataFrame] = {
            subj: loader.load_disfa_subject(subj, ANNOTATION_PATHS["disfa"])
            for subj in all_disfa
        }

        # Pre-load and group BP4D by (Subject, AU) to avoid repeated boolean masking
        bp4d_full_df = pd.read_csv(ANNOTATION_PATHS["bp4d"])
        bp4d_full_df = bp4d_full_df[bp4d_full_df["Intensity"] != 9]
        bp4d_grouped: dict[tuple, pd.DataFrame] = {
            (subj, au): grp[["Video", "FrameNo", "Intensity"]].copy()
            for (subj, au), grp in bp4d_full_df.groupby(["Subject", "AU"])
        }

        # Pre-cache BP4D+ annotations per (subject, AU)
        all_bp4dplus = SUBJECT_SPLITS["bp4dplus"]["train"] + SUBJECT_SPLITS["bp4dplus"]["test"]
        bp4dplus_cache: dict[tuple, dict] = {
            (subj, au_key): loader.load_bp4dplus_subject_au(
                subj, au_key, ANNOTATION_PATHS["bp4dplus"]
            )
            for subj in all_bp4dplus
            for au_key in AU_SOURCES
            if "bp4dplus" in AU_SOURCES[au_key]
        }

        # Collect: {(regime, split): [samples]}
        buckets: dict[tuple, list] = {
            (regime, split): [] for regime in REGIME_NAMES for split in ("train", "test")
        }

        for au_key in tqdm(BENCHMARK_AUS, desc="AUs"):
            sources = AU_SOURCES[au_key]
            au_label_bp4d = f"AU{au_key.replace('AU', '').zfill(2)}"

            for regime in REGIME_NAMES:
                for split in ["train", "test"]:
                    au_samples = []

                    for dataset in sources:
                        subjects = SUBJECT_SPLITS[dataset][split]
                        reader = readers[dataset]

                        if dataset == "disfa":
                            for subj in subjects:
                                neutral_key = NeutralFinder.get_primary(neutral_dict, "disfa", subj)
                                if neutral_key is None:
                                    continue
                                au_samples += self._sample_disfa(
                                    subj, au_key, regime, split,
                                    neutral_key, disfa_cache[subj], reader,
                                )

                        elif dataset == "bp4d":
                            for subj in subjects:
                                neutral_key = NeutralFinder.get_primary(neutral_dict, "bp4d", subj)
                                if neutral_key is None:
                                    continue
                                subj_df = bp4d_grouped.get((subj, au_label_bp4d), pd.DataFrame())
                                au_samples += self._sample_bp4d(
                                    subj, au_key, regime, split,
                                    neutral_key, subj_df, reader,
                                )

                        elif dataset == "bp4dplus":
                            for subj in subjects:
                                neutral_key = NeutralFinder.get_primary(neutral_dict, "bp4dplus", subj)
                                if neutral_key is None:
                                    continue
                                task_dfs = bp4dplus_cache.get((subj, au_key), {})
                                au_samples += self._sample_bp4dplus(
                                    subj, au_key, regime, split,
                                    neutral_key, task_dfs, reader,
                                )

                    buckets[(regime, split)].extend(au_samples)

        for reader in readers.values():
            reader.close()

        # Apply per-AU positive cap (different cap for train vs test)
        for (regime, split) in list(buckets.keys()):
            buckets[(regime, split)] = self._apply_au_cap(buckets[(regime, split)], split)

        # Write JSON files
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        stats = {}

        for (regime, split), samples in buckets.items():
            fname = output_path / f"{regime}_{split}.json"
            _write_json(samples, regime, split, str(fname))
            stats[f"{regime}_{split}"] = _compute_stats(samples)

        with open(output_path / "stats.json", "w") as f:
            json.dump(stats, f, indent=2)
        print("\nstats.json saved.")


# ------------------------------------------------------------------ #
#  Utilities                                                           #
# ------------------------------------------------------------------ #

def _write_json(samples: list[dict], regime: str, split: str, output_path: str) -> None:
    proto_cfg = REGIMES[regime]
    datasets_used = sorted({s["dataset"] for s in samples})

    data = {
        "meta": {
            "regime": regime,
            "split": split,
            "regime_name": proto_cfg["name"],
            "regime_description": (
                f"{proto_cfg['name']} AU activation: positives have intensity "
                f"{proto_cfg['intensity_min']}-{proto_cfg['intensity_max']}, negatives intensity 0"
            ),
            "intensity_min": proto_cfg["intensity_min"],
            "intensity_max": proto_cfg["intensity_max"],
            "total_samples": len(samples),
            "positive_samples": sum(1 for s in samples if s["binary_label"] == 1),
            "negative_samples": sum(1 for s in samples if s["binary_label"] == 0),
            "au_coverage": BENCHMARK_AUS,
            "datasets_used": datasets_used,
        },
        "samples": samples,
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"  {output_path}: {len(samples)} samples "
          f"(pos={data['meta']['positive_samples']}, neg={data['meta']['negative_samples']})")


def _compute_stats(samples: list[dict]) -> dict:
    per_au: dict[str, dict] = defaultdict(lambda: {"positive": 0, "negative": 0})
    per_dataset: dict[str, int] = defaultdict(int)

    for s in samples:
        au = s["au"]
        if s["binary_label"] == 1:
            per_au[au]["positive"] += 1
        else:
            per_au[au]["negative"] += 1
        per_dataset[s["dataset"]] += 1

    return {
        "total": len(samples),
        "positive": sum(1 for s in samples if s["binary_label"] == 1),
        "negative": sum(1 for s in samples if s["binary_label"] == 0),
        "per_au": dict(per_au),
        "per_dataset": dict(per_dataset),
    }
