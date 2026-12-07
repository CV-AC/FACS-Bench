"""Mutual-information estimator and subject bootstrap."""

import numpy as np

from facs_bench.readout.vinfo import hard_mi_bits, hard_mi_null, info_rows, label_entropy_bits


def test_mutual_information():
    y = np.array([1] * 25 + [0] * 75)
    assert abs(label_entropy_bits(y) - 0.8113) < 1e-4            # H(y) at the 1:3 ratio
    assert abs(hard_mi_bits(y, y) - label_entropy_bits(y)) < 1e-12   # perfect reader
    assert hard_mi_bits(y, np.ones_like(y)) == 0.0                   # constant reader
    rng = np.random.default_rng(0)
    yhat = rng.integers(0, 2, size=len(y))
    assert 0 <= hard_mi_bits(y, yhat) < 0.05
    assert hard_mi_null(y, yhat) > 0                                 # finite-sample floor
    assert hard_mi_null(y, yhat) == hard_mi_null(y, yhat)            # deterministic


def test_info_rows_skip_single_class_aus():
    recs = ([{"au": "AU1", "y_true": 1, "y_pred": 1}, {"au": "AU1", "y_true": 0, "y_pred": 0}]
            + [{"au": "AU2", "y_true": 0, "y_pred": 0}] * 3)
    rows = info_rows(recs)
    assert set(rows) == {"AU1"} and rows["AU1"]["f1"] == 1.0
