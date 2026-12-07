"""Integrity of the released benchmark manifests (no source datasets needed)."""

import json
from collections import Counter, defaultdict

import pytest

from facs_bench.constants import (
    AU_SOURCES, BENCHMARK_AUS, REGIME_NAMES, REGIMES, SPLITS, SUBJECT_SPLITS,
)
from facs_bench.data.benchmark import (
    frame_id, load_grounding_options, load_landmark_boxes, load_mismatched_references,
)
from facs_bench.paths import DATA_DIR, REPO_ROOT, benchmark_json

EXPECTED_SIZE = {("subtle", "train"): 10080, ("subtle", "test"): 2520,
                 ("salient", "train"): 9596, ("salient", "test"): 2380}


def samples(regime, split):
    return json.load(open(benchmark_json(regime, split)))["samples"]


@pytest.mark.parametrize("regime", REGIME_NAMES)
@pytest.mark.parametrize("split", SPLITS)
def test_manifest(regime, split):
    ss = samples(regime, split)
    assert len(ss) == EXPECTED_SIZE[(regime, split)]
    assert len({s["sample_id"] for s in ss}) == len(ss)
    cfg = REGIMES[regime]
    per_au = defaultdict(Counter)
    for s in ss:
        assert s["regime"] == regime and s["split"] == split
        assert s["subject_id"] in SUBJECT_SPLITS[s["dataset"]][split]
        assert s["dataset"] in AU_SOURCES[s["au"]]
        assert "lmdb_path" not in s and "/scratch" not in json.dumps(s)
        if s["binary_label"] == 1:
            assert cfg["intensity_min"] <= s["intensity"] <= cfg["intensity_max"]
        else:
            assert s["intensity"] == 0
        per_au[s["au"]][s["binary_label"]] += 1
    assert set(per_au) == set(BENCHMARK_AUS)
    cap = 180 if split == "train" else 45
    for au, c in per_au.items():
        assert c[0] == 3 * c[1], f"{au}: positive:negative must be exactly 1:3"
        assert c[1] <= cap


def test_splits_are_subject_disjoint():
    for ds, sp in SUBJECT_SPLITS.items():
        assert not set(sp["train"]) & set(sp["test"])
    assert {ds: (len(sp["train"]), len(sp["test"])) for ds, sp in SUBJECT_SPLITS.items()} == {
        "disfa": (22, 5), "bp4d": (33, 8), "bp4dplus": (132, 8)}


def test_one_reference_per_subject():
    nf = json.load(open(DATA_DIR / "neutral_frames.json"))
    for regime in REGIME_NAMES:
        for split in SPLITS:
            for s in samples(regime, split):
                assert s["neutral_frame_key"] == nf[s["dataset"]][s["subject_id"]]["primary_neutral_key"]


@pytest.mark.parametrize("regime", REGIME_NAMES)
def test_mismatched_references(regime):
    nf = json.load(open(DATA_DIR / "neutral_frames.json"))
    items = load_mismatched_references(regime)
    ss = samples(regime, "test")
    assert set(items) == {s["sample_id"] for s in ss}
    for s in ss:
        it = items[s["sample_id"]]
        assert it["donor_subject"] != s["subject_id"]
        assert it["neutral_frame_key"] == nf[s["dataset"]][it["donor_subject"]]["primary_neutral_key"]


@pytest.mark.parametrize("regime", REGIME_NAMES)
def test_grounding_options(regime):
    from facs_bench.tasks.grounding import make_options

    items = load_grounding_options(regime)
    boxes, failed = load_landmark_boxes()
    by_id = {s["sample_id"]: s for s in samples(regime, "test")}
    assert len(items) == len(by_id) - sum(frame_id(s) in failed for s in by_id.values())
    answers = Counter()
    for sid, it in items.items():
        s = by_id[sid]
        assert it["options"][it["answer"]] == s["au"]
        assert len(set(it["options"].values())) == 4
        assert all(au in boxes[frame_id(s)] for au in it["options"].values())
        answers[it["answer"]] += 1
    assert set(answers) == set("ABCD") and min(answers.values()) > 0.2 * len(items)
    # the generating procedure is deterministic
    sid = next(iter(items))
    s = by_id[sid]
    assert make_options(boxes[frame_id(s)], s["au"], sid) == make_options(boxes[frame_id(s)], s["au"], sid)


def test_human_study_subset():
    trials = json.load(open(REPO_ROOT / "data" / "human_study" / "trials.json"))["trials"]
    gt = json.load(open(REPO_ROOT / "data" / "human_study" / "ground_truth.json"))
    assert len(trials) == 224 == len(gt)
    by_id = {s["sample_id"]: s for r in REGIME_NAMES for s in samples(r, "test")}
    cells = defaultdict(Counter)
    for t in trials:
        s = by_id[t["sample_id"]]
        assert (s["au"], s["regime"], s["frame_key"]) == (t["au"], t["regime"], t["frame_key"])
        assert gt[t["trial_id"]]["binary_label"] == s["binary_label"]
        cells[(t["au"], t["regime"])][s["binary_label"]] += 1
    assert len(cells) == 28 and all(c == Counter({0: 6, 1: 2}) for c in cells.values())
