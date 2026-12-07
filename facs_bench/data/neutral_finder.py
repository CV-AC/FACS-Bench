"""Neutral-reference selection: per subject, the frame with the lowest summed
intensity over the AUs of its dataset listed in `AU_WITH_INTENSITY`.

Many frames of a subject tie at the minimum (typically sum 0). `find_all` breaks
ties by first occurrence in the subject's frame table (stable sort). The released
`data/benchmark/neutral_frames.json` was produced with an unstable sort whose tie
order depends on the CPU, so re-running the selection returns, for most subjects,
a *different frame with the same minimal intensity sum*. `verify` checks exactly
this property for the released references.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from facs_bench.constants import AU_WITH_INTENSITY, SUBJECT_SPLITS
from facs_bench.data.annotation_loader import AnnotationLoader
from facs_bench.data.lmdb_reader import LMDBReader
from facs_bench.paths import ANNOTATION_PATHS, LMDB_PATHS


class NeutralFinder:
    """Find the most neutral (lowest AU intensity sum) frames per subject."""

    def __init__(self, top_k: int = 5):
        self.top_k = top_k
        self._bp4d_df = None

    # ── per-subject intensity sums: Series(index = frame key, values = summed intensity) ──

    def _disfa_sums(self, subject_id: str) -> pd.Series:
        df = AnnotationLoader().load_disfa_subject(subject_id, ANNOTATION_PATHS["disfa"])
        au_sum = df.sum(axis=1)
        au_sum.index = [f"{subject_id}/{idx}.jpg" for idx in au_sum.index]
        return au_sum

    def _bp4d_sums(self, subject_id: str) -> pd.Series:
        if self._bp4d_df is None:
            df = pd.read_csv(ANNOTATION_PATHS["bp4d"])
            self._bp4d_df = df[df["Intensity"] != 9]          # 9 = not coded
        sub_df = self._bp4d_df[self._bp4d_df["Subject"] == subject_id]
        wide = sub_df.pivot_table(
            index=["Video", "FrameNo"], columns="AU", values="Intensity", aggfunc="first",
        ).fillna(0)
        au_sum = wide.sum(axis=1)
        au_sum.index = [f"{subject_id}/{video}/{frame_no}.jpg" for video, frame_no in au_sum.index]
        return au_sum

    def _bp4dplus_sums(self, subject_id: str) -> pd.Series:
        loader = AnnotationLoader()
        frames: dict[str, float] = {}
        for au_key in AU_WITH_INTENSITY["bp4dplus"]:
            tasks = loader.load_bp4dplus_subject_au(subject_id, au_key, ANNOTATION_PATHS["bp4dplus"])
            for task_id, df in tasks.items():
                key_prefix = f"{subject_id}/{task_id}/"
                for frame_no, intensity in df["intensity"].items():
                    key = f"{key_prefix}{frame_no}.jpg"
                    frames[key] = frames.get(key, 0.0) + float(intensity)
        return pd.Series(frames)

    def subject_sums(self, dataset: str, subject_id: str) -> pd.Series:
        return {"disfa": self._disfa_sums, "bp4d": self._bp4d_sums,
                "bp4dplus": self._bp4dplus_sums}[dataset](subject_id)

    # ── selection ────────────────────────────────────────────────────────────

    def _select(self, au_sum: pd.Series, lmdb_reader: LMDBReader) -> dict:
        """The top_k lowest-sum frames that exist in the LMDB (ties: first occurrence)."""
        neutral_frames = []
        for frame_key, total in au_sum.sort_values(kind="stable").items():
            if lmdb_reader.key_exists(frame_key):
                neutral_frames.append({"frame_key": frame_key, "au_intensity_sum": float(total)})
            if len(neutral_frames) >= self.top_k:
                break
        if not neutral_frames:
            return {"neutral_frames": [], "primary_neutral_key": None}
        return {
            "neutral_frames": neutral_frames,
            "primary_neutral_key": neutral_frames[0]["frame_key"],
        }

    def find_all(self, output_json: str) -> dict:
        result = {}
        for dataset in ("disfa", "bp4d", "bp4dplus"):
            reader = LMDBReader(LMDB_PATHS[dataset])
            subjects = SUBJECT_SPLITS[dataset]["train"] + SUBJECT_SPLITS[dataset]["test"]
            result[dataset] = {
                subj: self._select(self.subject_sums(dataset, subj), reader)
                for subj in tqdm(subjects, desc=f"{dataset} neutrals")
            }
            reader.close()

        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Saved neutral frames → {output_json}")
        return result

    def verify(self, reference_json: str) -> bool:
        """Check that every reference of `reference_json` attains its subject's minimal
        summed intensity among the frames available in the image LMDB."""
        reference = self.load(reference_json)
        all_ok = True
        for dataset, subjects in reference.items():
            reader = LMDBReader(LMDB_PATHS[dataset])
            bad, n_zero = [], 0
            for subj, info in tqdm(subjects.items(), desc=f"verify {dataset}"):
                au_sum = self.subject_sums(dataset, subj)
                best = self._select(au_sum, reader)["neutral_frames"][0]["au_intensity_sum"]
                key = info["primary_neutral_key"]
                if key not in au_sum.index or float(au_sum[key]) != best or not reader.key_exists(key):
                    bad.append(subj)
                elif best == 0.0:
                    n_zero += 1
            reader.close()
            print(f"[{dataset}] {len(subjects) - len(bad)}/{len(subjects)} references attain the "
                  f"subject's minimal intensity sum ({n_zero} with sum 0)"
                  + (f"; NOT minimal: {bad}" if bad else ""))
            all_ok &= not bad
        return all_ok

    # ── access helpers ───────────────────────────────────────────────────────

    @staticmethod
    def load(json_path: str) -> dict:
        with open(json_path) as f:
            return json.load(f)

    @staticmethod
    def get_primary(neutral_dict: dict, dataset: str, subject_id: str) -> "str | None":
        try:
            return neutral_dict[dataset][subject_id]["primary_neutral_key"]
        except KeyError:
            return None

    @staticmethod
    def get_random(neutral_dict: dict, dataset: str, subject_id: str,
                   rng: np.random.Generator) -> "str | None":
        try:
            frames = neutral_dict[dataset][subject_id]["neutral_frames"]
            return rng.choice([f["frame_key"] for f in frames])
        except (KeyError, ValueError):
            return None
