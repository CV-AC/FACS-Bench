"""Label efficiency of AU-specific linear probes (Fig. 5).

For each model, at the layer with the best full-data probe F1 on the depth ladder
(facs_bench/readout/layer_probe.py), a per-AU logistic-regression probe on the
neutral-paired difference feature is trained with N in {16, 32, 64, 128, 256}
labels per AU (3 label-selection seeds, stratified ~1:3 like the benchmark) and
with the full training split, and evaluated on the fixed test split.

Output: <results>/readout/label_efficiency.json
    {regime: {model: {"layer_pos": int, "f1": {"16": .., ..., "full": ..},
                      "seed_f1": {"16": [..3 seeds..], ...}}}}
"""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from facs_bench.constants import BENCHMARK_AUS, REGIME_NAMES
from facs_bench.data.benchmark import frame_id, load_benchmark
from facs_bench.paths import results_dir
from facs_bench.readout.layer_probe import layer_cache_dir

NGRID = [16, 32, 64, 128, 256]
SEEDS = 3


def best_layer_pos(model: str, regime: str, root=None) -> "int | None":
    j = layer_cache_dir(model, root) / f"{regime}_ladder.json"
    if not j.exists():
        return None
    f1 = [x if x is not None else -1 for x in json.load(open(j))["mean_f1_per_layer"]]
    return int(np.argmax(f1))


def load_layer(model: str, regime: str, split: str, pos: int, root=None) -> dict:
    z = np.load(layer_cache_dir(model, root) / f"{regime}_{split}.npz", allow_pickle=True)
    feats, keys = z["feats"], z["cache_keys"]
    fbk = {k: feats[i, pos, :] for i, k in enumerate(keys)}
    per_au: dict = {}
    for s in load_benchmark(regime, split)["samples"]:
        kt, kn = frame_id(s), frame_id(s, neutral=True)
        if kt not in fbk or kn not in fbk:
            continue
        d = per_au.setdefault(s["au"], {"X": [], "y": []})
        d["X"].append(fbk[kt] - fbk[kn]); d["y"].append(s["binary_label"])
    for au in per_au:
        per_au[au]["X"] = np.asarray(per_au[au]["X"], np.float32)
        per_au[au]["y"] = np.asarray(per_au[au]["y"], int)
    return per_au


def stratified_take(y: np.ndarray, n: int, rng: np.random.Generator):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    npos = max(1, int(round(n * 0.25)))             # ~1:3 like the benchmark
    nneg = n - npos
    return np.concatenate([rng.choice(pos, min(npos, len(pos)), replace=False),
                           rng.choice(neg, min(nneg, len(neg)), replace=False)])


def fit_eval(Xtr, ytr, Xte, yte) -> float:
    sc = StandardScaler()
    clf = LogisticRegression(class_weight="balanced", max_iter=500)
    clf.fit(sc.fit_transform(Xtr), ytr)
    return float(f1_score(yte, clf.predict(sc.transform(Xte)), zero_division=0))


def model_curve(model: str, regime: str, root=None) -> "dict | None":
    pos = best_layer_pos(model, regime, root)
    if pos is None:
        return None
    tr, te = load_layer(model, regime, "train", pos, root), load_layer(model, regime, "test", pos, root)
    usable = [au for au in BENCHMARK_AUS
              if au in tr and au in te and len(np.unique(tr[au]["y"])) >= 2 and len(te[au]["y"]) > 0]

    f1 = {"full": float(np.mean([fit_eval(tr[au]["X"], tr[au]["y"], te[au]["X"], te[au]["y"])
                                 for au in usable]))}
    seed_f1 = {}
    for n in NGRID:
        per_au_seed = []
        for au in usable:
            Xtr, ytr, Xte, yte = tr[au]["X"], tr[au]["y"], te[au]["X"], te[au]["y"]
            sd = []
            for s in range(SEEDS):
                take = stratified_take(ytr, n, np.random.default_rng(s))
                if take is None or len(np.unique(ytr[take])) < 2:
                    continue
                sd.append(fit_eval(Xtr[take], ytr[take], Xte, yte))
            if sd:
                per_au_seed.append(sd)
        f1[str(n)] = float(np.mean([np.mean(x) for x in per_au_seed]))
        seed_f1[str(n)] = [float(np.mean([x[s] for x in per_au_seed if len(x) > s]))
                           for s in range(SEEDS) if any(len(x) > s for x in per_au_seed)]
    return {"layer_pos": pos, "f1": f1, "seed_f1": seed_f1}


def run(models: list[str], root=None) -> dict:
    out = {regime: {} for regime in REGIME_NAMES}
    for model in models:
        for regime in REGIME_NAMES:
            curve = model_curve(model, regime, root)
            if curve is None:
                print(f"[skip] {model} {regime}: no layer ladder (run the layer probe first)")
                continue
            out[regime][model] = curve
            print(f"  {model:<18}{regime:<9}" + "".join(
                f"{k}:{100 * v:5.1f}  " for k, v in curve["f1"].items()))
    path = results_dir(root) / "readout" / "label_efficiency.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(path, "w"), indent=2)
    print(f"saved {path}")
    return out
