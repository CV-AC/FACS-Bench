"""Mutual-information estimators for the Readout diagnosis (all in bits).

For a reader's binary prediction yhat of an AU label y we use

    I(y; yhat) = H(y) - H(y | yhat)

estimated from the empirical 2x2 contingency table on the test split (plug-in),
minus a permutation null (mean MI after shuffling yhat, B = 50 permutations) that
removes the positive finite-sample floor. The same estimator is applied to every
reader: native VLM answers, linear probes, supervised CNNs.
"""

from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from facs_bench.io import load_result

LOG2 = np.log(2.0)
N_PERMUTATIONS = 50


def _entropy_bits(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / LOG2)


def label_entropy_bits(y: np.ndarray) -> float:
    """H(Y): entropy of the label marginal."""
    _, c = np.unique(y, return_counts=True)
    return _entropy_bits(c / c.sum())


def hard_mi_bits(y: np.ndarray, yhat: np.ndarray) -> float:
    """I(Y; Yhat) in bits from the empirical 2x2 joint (plug-in)."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    n = len(y)
    if n == 0:
        return 0.0
    mi = 0.0
    for a in (0, 1):
        pa = (y == a).mean()
        if pa == 0:
            continue
        for b in (0, 1):
            pb = (yhat == b).mean()
            pab = ((y == a) & (yhat == b)).mean()
            if pab > 0 and pb > 0:
                mi += pab * np.log(pab / (pa * pb))
    return float(mi / LOG2)


def hard_mi_null(y: np.ndarray, yhat: np.ndarray, n_perm: int = N_PERMUTATIONS, seed: int = 0) -> float:
    """Mean MI under label/prediction independence — the finite-sample floor."""
    rng = np.random.default_rng(seed)
    yhat = np.asarray(yhat)
    return float(np.mean([hard_mi_bits(y, rng.permutation(yhat)) for _ in range(n_perm)]))


def per_au_from_records(records: list) -> dict:
    """{au: (y_true[], y_pred[])} from prediction records, keeping record order."""
    out: dict = {}
    for r in records:
        out.setdefault(r["au"], ([], []))
        out[r["au"]][0].append(int(r["y_true"]))
        out[r["au"]][1].append(int(r["y_pred"]))
    return {au: (np.array(a), np.array(b)) for au, (a, b) in out.items()}


def info_rows(records: list) -> dict:
    """Per-AU {mi, null, hy, f1, n} for a list of prediction records."""
    rows = {}
    for au, (yt, yp) in per_au_from_records(records).items():
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        rows[au] = {
            "mi":   hard_mi_bits(yt, yp),
            "null": hard_mi_null(yt, yp),
            "hy":   label_entropy_bits(yt),
            "f1":   float(f1_score(yt, yp, zero_division=0)),
            "n":    len(yt),
        }
    return rows


def info_rows_from_json(path: "str | Path") -> "dict | None":
    """`info_rows` of a result file holding a `records` list; None if it is missing."""
    result = load_result(path)
    return None if result is None else info_rows(result["records"])


def macro(rows: dict, key: str) -> float:
    vals = [r[key] for r in rows.values()]
    return float(np.mean(vals)) if vals else float("nan")


def net_per_au(rows: dict) -> dict:
    """{au: null-adjusted information in bits} = MI - permutation null."""
    return {au: r["mi"] - r["null"] for au, r in rows.items()}
