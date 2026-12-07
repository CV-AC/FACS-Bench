import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def compute_f1(y_true: list[int], y_pred: list[int]) -> dict:
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    tpr = float(recall_score(y_true, y_pred, zero_division=0))
    tn  = int(((y_true == 0) & (y_pred == 0)).sum())
    fp  = int(((y_true == 0) & (y_pred == 1)).sum())
    tnr = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ba  = (tpr + tnr) / 2 if not np.isnan(tnr) else float("nan")
    return {
        "f1":                float(f1_score(y_true, y_pred, zero_division=0)),
        "precision":         float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":            tpr,
        "balanced_accuracy": ba,
        "support":           int(y_true.sum()),
        "total":             len(y_true),
    }


def _icc31(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """ICC(3,1) — two-way mixed, absolute agreement, single rater."""
    n = len(y_true)
    if n < 2:
        return float("nan")
    grand_mean = (y_true + y_pred).mean() / 2
    ss_between = 2 * (
        ((y_true + y_pred) / 2 - grand_mean) ** 2
    ).sum() / (n - 1)
    ss_error = ((y_true - y_pred) ** 2).sum() / (2 * n)
    ms_r = ss_between
    ms_e = ss_error
    icc = (ms_r - ms_e) / (ms_r + ms_e)
    return float(np.clip(icc, -1.0, 1.0))


def compute_intensity_metrics(
    y_true: list[float],
    y_pred: list[float],
) -> dict:
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true > 0  # only on activated frames
    yt, yp = y_true[mask], y_pred[mask]
    if len(yt) < 2:
        return {"mse": float("nan"), "mae": float("nan"), "icc": float("nan")}
    return {
        "mse": float(np.mean((yt - yp) ** 2)),
        "mae": float(np.mean(np.abs(yt - yp))),
        "icc": _icc31(yt, yp),
    }


def compute_all_au_metrics(
    predictions: dict,
    au_list: list[str],
) -> dict:
    per_au = {}
    for au in au_list:
        if au not in predictions:
            continue
        p = predictions[au]
        f1_info = compute_f1(p["y_true_binary"], p["y_pred_binary"])
        int_info = compute_intensity_metrics(p["y_true_intensity"], p["y_pred_intensity"])
        per_au[au] = {**f1_info, **int_info}

    valid = [v for v in per_au.values() if not np.isnan(v.get("f1", float("nan")))]
    valid_ba  = [v["balanced_accuracy"] for v in valid if not np.isnan(v.get("balanced_accuracy", float("nan")))]
    valid_icc = [v["icc"] for v in valid if not np.isnan(v.get("icc", float("nan")))]
    valid_mse = [v["mse"] for v in valid if not np.isnan(v.get("mse", float("nan")))]
    return {
        "per_au":   per_au,
        "mean_f1":  float(np.mean([v["f1"] for v in valid])) if valid else float("nan"),
        "mean_ba":  float(np.mean(valid_ba))  if valid_ba  else float("nan"),
        "mean_icc": float(np.mean(valid_icc)) if valid_icc else float("nan"),
        "mean_mse": float(np.mean(valid_mse)) if valid_mse else float("nan"),
    }


def print_results_table(results: dict, title: str = "") -> None:
    W = 67
    print("=" * W)
    if title:
        print(f"  {title}")
        print("=" * W)
    print(f"{'AU':<8}{'F1':>7}{'Prec':>7}{'Rec':>7}{'BA':>7}{'MSE':>7}{'ICC':>7}{'N+':>7}")
    print("-" * W)
    for au, m in sorted(results["per_au"].items()):
        print(
            f"{au:<8}"
            f"{m.get('f1', float('nan')):>7.3f}"
            f"{m.get('precision', float('nan')):>7.3f}"
            f"{m.get('recall', float('nan')):>7.3f}"
            f"{m.get('balanced_accuracy', float('nan')):>7.3f}"
            f"{m.get('mse', float('nan')):>7.3f}"
            f"{m.get('icc', float('nan')):>7.3f}"
            f"{m.get('support', 0):>7d}"
        )
    print("-" * W)
    print(
        f"{'Mean':<8}"
        f"{results.get('mean_f1', float('nan')):>7.3f}"
        f"{'':>7}{'':>7}"
        f"{results.get('mean_ba', float('nan')):>7.3f}"
        f"{results.get('mean_mse', float('nan')):>7.3f}"
        f"{results.get('mean_icc', float('nan')):>7.3f}"
    )
    print("=" * W)
