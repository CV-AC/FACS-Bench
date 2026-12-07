"""Human-VLM comparison on the shared 224-trial subset (Table 4).

Every system — annotator or VLM — answers the same matched-Reference question
(neutral reference + target, AU definition given, yes/no) on the same trials.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from facs_bench.constants import BENCHMARK_AUS, DATASETS, REGIME_NAMES
from facs_bench.data.benchmark import attach_paths
from facs_bench.paths import REPO_ROOT

STUDY_DIR = REPO_ROOT / "data" / "human_study"
N_BOOT = 2000
SEED = 42


def load_trials() -> list[dict]:
    with open(STUDY_DIR / "trials.json") as f:
        return attach_paths(json.load(f)["trials"])


def load_ground_truth() -> dict:
    with open(STUDY_DIR / "ground_truth.json") as f:
        return json.load(f)


def load_predictions(jsonl_path: "str | Path") -> dict:
    """{trial_id: {"pred": 0/1, "elapsed_ms": int | None}} from a responses file.

    Each line holds a `trial_id` and either `raw_text` (VLM answer, parsed with
    the benchmark's yes/no parser) or `response` (0/1, human answer).
    """
    from facs_bench.parsing import parse_yes_no

    out = {}
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            pred = int(row["response"]) if "response" in row else parse_yes_no(row["raw_text"])
            out[row["trial_id"]] = {"pred": pred, "elapsed_ms": row.get("elapsed_ms")}
    return out


def _f1(tp: float, fp: float, fn: float) -> float:
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0


def _counts(rows: list[tuple]) -> dict:
    """rows: (au, y_true, y_pred) -> {au: [tp, fp, fn]}"""
    c = defaultdict(lambda: [0, 0, 0])
    for au, yt, yp in rows:
        if yt == 1 and yp == 1:
            c[au][0] += 1
        elif yt == 0 and yp == 1:
            c[au][1] += 1
        elif yt == 1 and yp == 0:
            c[au][2] += 1
        else:
            c[au]
    return c


def score(predictions: dict, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Per-regime: per-AU F1, macro F1 (the metric of Table 4), pooled F1 with a
    dataset-stratified subject-bootstrap 95% CI, and response-time statistics."""
    trials, gt = load_trials(), load_ground_truth()
    out = {}
    for regime in REGIME_NAMES:
        rows = []           # (subject key, au, y_true, y_pred)
        for t in trials:
            if t["regime"] != regime or t["trial_id"] not in predictions:
                continue
            rows.append(((t["dataset"], t["subject_id"]), t["au"],
                         gt[t["trial_id"]]["binary_label"], predictions[t["trial_id"]]["pred"]))
        c = _counts([r[1:] for r in rows])
        per_au = {au: 100 * _f1(*c[au]) for au in BENCHMARK_AUS if au in c}
        tot = np.sum([c[au] for au in c], axis=0) if c else np.zeros(3)

        # pooled-F1 CI: resample subjects with replacement within each source dataset
        by_subj = defaultdict(list)
        for r in rows:
            by_subj[r[0]].append(r[1:])
        subj_tot = {k: np.sum(list(_counts(v).values()), axis=0) for k, v in by_subj.items()}
        by_ds = {d: [k for k in subj_tot if k[0] == d] for d in DATASETS}
        rng = np.random.default_rng(seed)
        boot = []
        for _ in range(n_boot):
            s = np.zeros(3)
            for d in DATASETS:
                if by_ds[d]:
                    for i in rng.integers(0, len(by_ds[d]), size=len(by_ds[d])):
                        s += subj_tot[by_ds[d][i]]
            boot.append(_f1(*s))
        lo, hi = np.percentile(boot, [2.5, 97.5]) if boot else (float("nan"), float("nan"))
        out[regime] = {
            "n": len(rows), "per_au": per_au,
            "macro_f1": float(np.mean(list(per_au.values()))) if per_au else float("nan"),
            "pooled_f1": 100 * _f1(*tot), "pooled_ci": [100 * lo, 100 * hi],
        }
    times = [p["elapsed_ms"] for p in predictions.values() if p.get("elapsed_ms") is not None]
    out["time_s"] = ({"mean": float(np.mean(times)) / 1000, "median": float(np.median(times)) / 1000}
                     if times else None)
    return out
