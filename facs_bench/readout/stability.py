"""Probe stability under training-subject resampling (appendix, Table XII).

For every model and regime, the per-AU logistic-regression probe is refitted on
5 training sets obtained by resampling the training SUBJECTS with replacement and
evaluated on the fixed test split; mean and standard deviation of the macro F1
across the refits are reported.

The fit reproduces sklearn's LogisticRegression(C=1.0, class_weight="balanced",
solver="lbfgs") objective with torch L-BFGS so that it can run on a GPU:

    min_w  0.5 * ||w||^2 + C * sum_i weight_i * log(1 + exp(-y_i * (w.x_i + b)))

Note: resampling seeds are derived from a stable CRC32 of (model, regime). The
published table used Python's per-process string hash for the same purpose, so
individual draws — and therefore the last digits — differ from Table XII.
"""

import json
import zlib
from collections import defaultdict

import numpy as np
import torch

from facs_bench.constants import BENCHMARK_AUS, REGIME_NAMES
from facs_bench.data.benchmark import load_benchmark
from facs_bench.io import feature_path
from facs_bench.paths import results_dir

N_SEEDS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def f1_fast(yt, yp) -> float:
    yt = np.asarray(yt); yp = np.asarray(yp)
    tp = np.sum((yt == 1) & (yp == 1)); fp = np.sum((yt == 0) & (yp == 1)); fn = np.sum((yt == 1) & (yp == 0))
    if tp == 0:
        return 0.0
    p, r = tp / (tp + fp), tp / (tp + fn)
    return 2 * p * r / (p + r)


def fit_logreg(X, y, C: float = 1.0, max_iter: int = 200):
    n, d = X.shape
    Xt = torch.as_tensor(X, dtype=torch.float64, device=DEVICE)
    yt = torch.as_tensor(y, dtype=torch.float64, device=DEVICE)
    n_pos = yt.sum().item(); n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    w_pos = n / (2.0 * n_pos); w_neg = n / (2.0 * n_neg)
    sample_w = torch.where(yt == 1, torch.full_like(yt, w_pos), torch.full_like(yt, w_neg))
    w = torch.zeros(d, dtype=torch.float64, device=DEVICE, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, device=DEVICE, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = Xt @ w + b
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, yt, weight=sample_w, reduction="sum")
        loss = 0.5 * (w @ w) + C * bce
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def predict(w, b, X) -> np.ndarray:
    Xt = torch.as_tensor(X, dtype=torch.float64, device=DEVICE)
    return ((Xt @ w + b) > 0).cpu().numpy().astype(int)


def standardize(X_tr, X_te):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return (X_tr - mu) / sd, (X_te - mu) / sd


def load_cache(model: str, regime: str, split: str, root=None):
    z = np.load(feature_path(model, regime, split, root), allow_pickle=True)
    delta = (z["feats_target"] - z["feats_neutral"]).astype(np.float64)
    return delta, z["labels"].astype(int), z["aus"], z["sample_ids"]


def run(models: list[str], root=None) -> dict:
    print(f"device: {DEVICE}")
    results: dict = {}
    for m in models:
        results[m] = {}
        for regime in REGIME_NAMES:
            try:
                delta_tr, y_tr, aus_tr, sids_tr = load_cache(m, regime, "train", root)
                delta_te, y_te, aus_te, _ = load_cache(m, regime, "test", root)
            except FileNotFoundError:
                print(f"[skip] {m} {regime}: no cached features")
                continue
            # resampling unit: a training subject of one source dataset
            subj_of = {s["sample_id"]: f"{s['dataset']}/{s['subject_id']}"
                       for s in load_benchmark(regime, "train")["samples"]}
            subj_tr = np.array([subj_of[str(sid)] for sid in sids_tr])
            train_subjects = sorted(set(subj_tr))
            subj_to_idx = defaultdict(list)
            for i, s in enumerate(subj_tr):
                subj_to_idx[s].append(i)

            seed_f1s = []
            for seed in range(N_SEEDS):
                rng = np.random.default_rng(seed * 1000 + zlib.crc32(f"{m}/{regime}".encode()) % 1000)
                chosen = rng.choice(train_subjects, size=len(train_subjects), replace=True)
                idx = np.array([i for cs in chosen for i in subj_to_idx[cs]])
                f1s = []
                for au in BENCHMARK_AUS:
                    tr_mask = (aus_tr[idx] == au)
                    te_mask = (aus_te == au)
                    if tr_mask.sum() < 2 or te_mask.sum() == 0:
                        continue
                    X = delta_tr[idx][tr_mask]; y = y_tr[idx][tr_mask]
                    if len(set(y)) < 2:
                        continue
                    Xs, Xtes = standardize(X, delta_te[te_mask])
                    fit = fit_logreg(Xs, y)
                    if fit is None:
                        continue
                    f1s.append(f1_fast(y_te[te_mask], predict(*fit, Xtes)))
                seed_f1s.append(float(np.mean(f1s)) if f1s else float("nan"))
            results[m][regime] = {
                "mean": float(np.mean(seed_f1s)) * 100,
                "std": float(np.std(seed_f1s)) * 100,
                "seeds": [round(v * 100, 2) for v in seed_f1s],
            }
            print(f"{m:<18}{regime:<9}{results[m][regime]['mean']:6.2f} ± {results[m][regime]['std']:.2f}",
                  flush=True)
    out = results_dir(root) / "readout" / "probe_stability.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out, "w"), indent=2)
    print(f"saved {out}")
    return results
