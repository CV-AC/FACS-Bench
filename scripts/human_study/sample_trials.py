"""Sample the human-study subset: 8 image-AU pairs (2 positive + 6 negative) per AU
and activation regime from the test split, 224 trials in total.

    python scripts/human_study/sample_trials.py --out /tmp/human_study

Picks are spread over the source datasets (proportionally to availability) and
over subjects (round-robin). The reference shown for a trial is the subject's
neutral frame re-verified against the raw annotations to have intensity 0 for
EVERY AU annotated in its dataset (BP4D+ AU6 included); subjects without such a
frame are excluded. The released subset (data/human_study/) was drawn with seed 42.

Requires the source datasets and a neutral-frame file computed over all annotated
AUs (`--neutral-json`).
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

from facs_bench.constants import BENCHMARK_AUS, REGIME_NAMES
from facs_bench.data.benchmark import load_benchmark
from facs_bench.paths import ANNOTATION_PATHS

SEED = 42
N_POS, N_NEG = 2, 6          # keeps the benchmark's 1:3 ratio

_DISFA_AU_COLS = ["au1", "au2", "au4", "au5", "au6", "au9",
                  "au12", "au15", "au17", "au20", "au25", "au26"]
_BP4DPLUS_AU_DIRS = ["AU06", "AU10", "AU12", "AU14", "AU17"]


def build_neutral_verifiers() -> dict:
    """dataset -> f(subject_id, frame_key) -> True iff every annotated AU has intensity 0."""
    disfa_cache: dict = {}

    def check_disfa(subject_id: str, frame_key: str) -> bool:
        if subject_id not in disfa_cache:
            disfa_cache[subject_id] = pd.read_csv(Path(ANNOTATION_PATHS["disfa"]) / f"{subject_id}.csv")
        df = disfa_cache[subject_id]
        frame_idx = int(frame_key.split("/")[-1].replace(".jpg", ""))
        row = df[df["Frames"] == frame_idx + 1]
        return (not row.empty) and bool((row[_DISFA_AU_COLS].iloc[0] == 0).all())

    bp4d_df = pd.read_csv(ANNOTATION_PATHS["bp4d"])
    bp4d_df = bp4d_df[bp4d_df["Intensity"] != 9]

    def check_bp4d(subject_id: str, frame_key: str) -> bool:
        _, video, frame_str = frame_key.split("/")
        rows = bp4d_df[(bp4d_df["Subject"] == subject_id) & (bp4d_df["Video"] == video)
                       & (bp4d_df["FrameNo"] == int(frame_str.replace(".jpg", "")))]
        return bool((rows["Intensity"] == 0).all())

    bp4dplus_cache: dict = {}

    def check_bp4dplus(subject_id: str, frame_key: str) -> bool:
        _, task, frame_str = frame_key.split("/")
        frame_no = int(frame_str.replace(".jpg", ""))
        for dirname in _BP4DPLUS_AU_DIRS:
            ck = (subject_id, task, dirname)
            if ck not in bp4dplus_cache:
                f = Path(ANNOTATION_PATHS["bp4dplus"]) / dirname / f"{subject_id}_{task}_{dirname}.csv"
                bp4dplus_cache[ck] = (
                    pd.read_csv(f, header=None, names=["frame_no", "intensity"]).set_index("frame_no")
                    if f.exists() else None)
            df = bp4dplus_cache[ck]
            if df is not None and frame_no in df.index and df.loc[frame_no, "intensity"] != 0:
                return False
        return True

    return {"disfa": check_disfa, "bp4d": check_bp4d, "bp4dplus": check_bp4dplus}


def _pick_diverse_subjects(pool: list, k: int, rng: random.Random) -> list:
    """Round-robin across subjects so each contributes one sample before any repeats."""
    by_subj = defaultdict(list)
    for s in pool:
        by_subj[s["subject_id"]].append(s)
    subjects = list(by_subj)
    rng.shuffle(subjects)
    for subj in subjects:
        rng.shuffle(by_subj[subj])
    picked = []
    while len(picked) < k:
        progressed = False
        for subj in subjects:
            if len(picked) >= k:
                break
            if by_subj[subj]:
                picked.append(by_subj[subj].pop())
                progressed = True
        if not progressed:
            break
    return picked


def stratified_pick(candidates: list, k: int, rng: random.Random) -> list:
    """k picks, allocated across datasets proportionally to availability."""
    if k <= 0 or not candidates:
        return []
    by_ds = defaultdict(list)
    for s in candidates:
        by_ds[s["dataset"]].append(s)
    datasets = list(by_ds)
    rng.shuffle(datasets)
    raw = {ds: k * len(by_ds[ds]) / len(candidates) for ds in datasets}
    alloc = {ds: int(raw[ds]) for ds in datasets}
    order = sorted(datasets, key=lambda d: raw[d] - alloc[d], reverse=True)
    for ds in order[: k - sum(alloc.values())]:
        alloc[ds] += 1
    picked = []
    for ds in datasets:
        picked.extend(_pick_diverse_subjects(by_ds[ds], alloc[ds], rng))
    return picked


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--neutral-json", required=True,
                    help="neutral frames selected over ALL annotated AUs of each dataset")
    args = ap.parse_args()

    rng = random.Random(SEED)
    neutral_frames = json.load(open(args.neutral_json))
    verifiers = build_neutral_verifiers()
    ok_cache: dict = {}

    def verified_neutral(s: dict):
        ck = (s["dataset"], s["subject_id"])
        if ck not in ok_cache:
            key = neutral_frames.get(ck[0], {}).get(ck[1], {}).get("primary_neutral_key")
            ok_cache[ck] = key if key and verifiers[ck[0]](ck[1], key) else None
        return ok_cache[ck]

    trials, ground_truth, idx = [], {}, 0
    for regime in REGIME_NAMES:
        by_au = defaultdict(list)
        for s in load_benchmark(regime, "test")["samples"]:
            if verified_neutral(s) is not None:
                by_au[s["au"]].append(s)
        for au in BENCHMARK_AUS:
            pos = [s for s in by_au[au] if s["binary_label"] == 1]
            neg = [s for s in by_au[au] if s["binary_label"] == 0]
            for s in stratified_pick(pos, N_POS, rng) + stratified_pick(neg, N_NEG, rng):
                idx += 1
                tid = f"T{idx:04d}"
                trials.append({"trial_id": tid, "sample_id": s["sample_id"], "au": au,
                               "regime": regime, "dataset": s["dataset"],
                               "subject_id": s["subject_id"], "frame_key": s["frame_key"],
                               "neutral_frame_key": verified_neutral(s)})
                ground_truth[tid] = {"binary_label": s["binary_label"],
                                     "intensity": s["intensity"], "facs_level": s["facs_level"]}
    rng.shuffle(trials)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"meta": {"n_trials": len(trials)}, "trials": trials},
              open(out / "trials.json", "w"), indent=1)
    json.dump(ground_truth, open(out / "ground_truth.json", "w"), indent=1)
    print(f"{len(trials)} trials → {out}")
