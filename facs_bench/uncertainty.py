"""Dataset-stratified subject bootstrap (appendix "Uncertainty Estimation").

Image-AU pairs of one subject share the facial identity and, in the Reference
condition, the same neutral frame, so SUBJECTS — not pairs — are resampled. Each
replicate draws subjects with replacement within each source dataset (5 DISFA,
8 BP4D, 8 BP4D+), keeps all pairs of a drawn subject together, and recomputes the
macro per-AU F1. Paired quantities (e.g. matched Reference minus Solo) use the
same subject draw for both conditions.

This module implements the procedure as described in the appendix; it is a clean
re-implementation, so interval end points can differ in the last digit from the
published tables.
"""

from collections import defaultdict

import numpy as np

from facs_bench.constants import BENCHMARK_AUS, DATASETS

N_BOOT = 1000
SEED = 42


def subject_of(sample_id_to_sample: dict, sample_id: str) -> tuple[str, str]:
    s = sample_id_to_sample[sample_id]
    return s["dataset"], s["subject_id"]


def _macro_f1_from_counts(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> float:
    """Macro F1 over AUs from per-AU confusion counts; AUs without positives are skipped."""
    f1s = []
    for a in range(len(tp)):
        if tp[a] + fn[a] == 0:
            continue
        denom = 2 * tp[a] + fp[a] + fn[a]
        f1s.append(2 * tp[a] / denom if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else float("nan")


class SubjectCounts:
    """Per-(dataset, subject) per-AU TP / FP / FN counts of one set of records."""

    def __init__(self, records: list[dict], samples_by_id: dict):
        au_idx = {au: i for i, au in enumerate(BENCHMARK_AUS)}
        self.counts = defaultdict(lambda: np.zeros((3, len(BENCHMARK_AUS))))
        for r in records:
            key = subject_of(samples_by_id, r["sample_id"])
            a = au_idx[r["au"]]
            yt, yp = int(r["y_true"]), int(r["y_pred"])
            if yt == 1 and yp == 1:
                self.counts[key][0, a] += 1
            elif yt == 0 and yp == 1:
                self.counts[key][1, a] += 1
            elif yt == 1 and yp == 0:
                self.counts[key][2, a] += 1
            else:
                self.counts[key]            # touch: subject exists even with no TP/FP/FN
        self.subjects = sorted(self.counts)

    def f1(self, draw: "list | None" = None) -> float:
        keys = self.subjects if draw is None else draw
        total = sum((self.counts[k] for k in keys if k in self.counts),
                    np.zeros((3, len(BENCHMARK_AUS))))
        return _macro_f1_from_counts(*total)


def stratified_draws(subjects: list[tuple[str, str]], n_boot: int = N_BOOT, seed: int = SEED):
    """Yield subject lists: resampled with replacement within each source dataset."""
    rng = np.random.default_rng(seed)
    by_ds = {d: [s for s in subjects if s[0] == d] for d in DATASETS}
    for _ in range(n_boot):
        draw = []
        for d in DATASETS:
            if by_ds[d]:
                idx = rng.integers(0, len(by_ds[d]), size=len(by_ds[d]))
                draw += [by_ds[d][i] for i in idx]
        yield draw


def bootstrap_f1(records: list[dict], samples_by_id: dict, n_boot: int = N_BOOT,
                 seed: int = SEED) -> dict:
    """Point estimate and 95% CI (in %) of the macro per-AU F1."""
    sc = SubjectCounts(records, samples_by_id)
    boot = np.array([sc.f1(d) for d in stratified_draws(sc.subjects, n_boot, seed)])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {"f1": 100 * sc.f1(), "ci_low": 100 * lo, "ci_high": 100 * hi}


def paired_bootstrap(records_a: list[dict], records_b: list[dict], samples_by_id: dict,
                     n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Difference F1(a) - F1(b) with a 95% CI (in %), same subject draw for both."""
    sa, sb = SubjectCounts(records_a, samples_by_id), SubjectCounts(records_b, samples_by_id)
    subjects = sorted(set(sa.subjects) | set(sb.subjects))
    boot = np.array([sa.f1(d) - sb.f1(d) for d in stratified_draws(subjects, n_boot, seed)])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {"diff": 100 * (sa.f1() - sb.f1()), "ci_low": 100 * lo, "ci_high": 100 * hi}
