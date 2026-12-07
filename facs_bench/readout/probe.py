"""Readout probe: AU-specific linear probes on frozen visual features.

A frozen VLM visual encoder embeds the target frame and its matched neutral
reference separately; one logistic-regression probe per AU is trained on the
difference feature delta(x, r) = phi(x) - phi(r) using the training split and
evaluated on the subject-disjoint test split.
"""

import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from facs_bench.constants import BENCHMARK_AUS
from facs_bench.data.benchmark import ImageStore, load_benchmark_file


# ── Feature extraction (GPU, cached to disk) ─────────────────────────────────

def extract_features(encoder, json_path: str, cache_path: str) -> None:
    """
    Encode every (neutral, target) pair in the benchmark split.
    Saves a .npz with feats_target, feats_neutral, labels, aus, sample_ids.
    """
    if Path(cache_path).exists():
        print(f"[skip] cache exists: {cache_path}")
        return

    samples = load_benchmark_file(json_path)["samples"]

    store = ImageStore()
    feat_t, feat_n, labels, aus, ids = [], [], [], [], []

    for s in tqdm(samples, desc=f"Encoding → {Path(cache_path).name}"):
        feat_t.append(encoder.encode(store.target(s)))
        feat_n.append(encoder.encode(store.neutral(s)))
        labels.append(s["binary_label"])
        aus.append(s["au"])
        ids.append(s["sample_id"])

    store.close()

    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        feats_target  = np.array(feat_t,  dtype=np.float32),
        feats_neutral = np.array(feat_n,  dtype=np.float32),
        labels        = np.array(labels,  dtype=np.int32),
        aus           = np.array(aus,     dtype=object),
        sample_ids    = np.array(ids,     dtype=object),
    )
    print(f"Saved {len(samples)} samples → {cache_path}")


# ── Probe (CPU, sklearn) ──────────────────────────────────────────────────────

class CDProbe:
    """
    Per-AU logistic-regression probes on delta = f_target - f_neutral.

    - one probe per AU, fitted on the subject-disjoint training split
    - features standardised with statistics of the training split
    - class_weight="balanced" (the benchmark is 1:3 positive:negative)
    - L2 regularisation C = 1.0, lbfgs, max_iter = 1000
    """

    def __init__(self):
        self.probes:  dict[str, LogisticRegression] = {}
        self.scalers: dict[str, StandardScaler]     = {}

    @staticmethod
    def _load(cache_path: str):
        d = np.load(cache_path, allow_pickle=True)
        delta = (d["feats_target"] - d["feats_neutral"]).astype(np.float32)
        return delta, d["labels"].astype(int), d["aus"]

    def train(self, train_cache: str) -> None:
        delta, labels, aus = self._load(train_cache)
        for au in BENCHMARK_AUS:
            mask = (aus == au)
            if mask.sum() < 2:
                continue
            X, y = delta[mask], labels[mask]
            scaler = StandardScaler()
            X_s = scaler.fit_transform(X)
            probe = LogisticRegression(
                class_weight="balanced", max_iter=1000, C=1.0, solver="lbfgs",
            )
            probe.fit(X_s, y)
            self.probes[au]  = probe
            self.scalers[au] = scaler
        print(f"Trained {len(self.probes)} AU probes.")

    def evaluate(self, test_cache: str) -> dict:
        delta, labels, aus = self._load(test_cache)
        per_au: dict = {}
        f1s = []
        for au in BENCHMARK_AUS:
            if au not in self.probes:
                continue
            mask = (aus == au)
            if mask.sum() == 0:
                continue
            X_s  = self.scalers[au].transform(delta[mask])
            pred = self.probes[au].predict(X_s)
            f1   = float(f1_score(labels[mask], pred, zero_division=0))
            per_au[au] = {"f1": f1, "n": int(mask.sum())}
            f1s.append(f1)
        mean_f1 = float(np.mean(f1s)) if f1s else 0.0
        return {"mean_f1": mean_f1, "per_au": per_au}

    def predict_records(self, test_cache: str) -> list[dict]:
        """Hard test predictions (probability >= 0.5) in benchmark order, in the same
        record format as the VLM outputs: {sample_id, au, y_true, y_pred}."""
        d = np.load(test_cache, allow_pickle=True)
        delta = (d["feats_target"] - d["feats_neutral"]).astype(np.float32)
        labels, aus, ids = d["labels"].astype(int), d["aus"], d["sample_ids"]
        pred = np.zeros(len(labels), dtype=int)
        for au in BENCHMARK_AUS:
            mask = (aus == au)
            if au not in self.probes or mask.sum() == 0:
                continue
            logit = self.probes[au].decision_function(self.scalers[au].transform(delta[mask]))
            pred[mask] = ((1 / (1 + np.exp(-logit))) >= 0.5).astype(int)
        return [
            {"sample_id": str(ids[i]), "au": str(aus[i]),
             "y_true": int(labels[i]), "y_pred": int(pred[i])}
            for i in range(len(labels)) if str(aus[i]) in self.probes
        ]

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        pickle.dump({"probes": self.probes, "scalers": self.scalers}, open(path, "wb"))

    def load(self, path: str) -> None:
        d = pickle.load(open(path, "rb"))
        self.probes  = d["probes"]
        self.scalers = d["scalers"]
