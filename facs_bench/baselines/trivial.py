"""Trivial sanity baselines: All-YES, All-NO, Random (no model, no GPU).

Under the fixed 1:3 positive:negative ratio an always-active predictor obtains
F1 = 40.0% for every AU.
"""

import json
import random
from pathlib import Path

from facs_bench.constants import BENCHMARK_AUS
from facs_bench.data.benchmark import load_benchmark
from facs_bench.metrics import compute_all_au_metrics, print_results_table

BASELINES = ["all_yes", "all_no", "random"]


def evaluate_trivial(baseline: str, regime: str, output_path: "str | None" = None,
                     seed: int = 42) -> dict:
    assert baseline in BASELINES, f"Unknown baseline: {baseline}"
    rng = random.Random(seed)
    per_au = {
        au: {"y_true_binary": [], "y_pred_binary": [],
             "y_true_intensity": [], "y_pred_intensity": []}
        for au in BENCHMARK_AUS
    }
    records = []
    for s in load_benchmark(regime, "test")["samples"]:
        y_pred = 1 if baseline == "all_yes" else 0 if baseline == "all_no" else rng.randint(0, 1)
        per_au[s["au"]]["y_true_binary"].append(s["binary_label"])
        per_au[s["au"]]["y_pred_binary"].append(y_pred)
        per_au[s["au"]]["y_true_intensity"].append(float(s["intensity"]))
        per_au[s["au"]]["y_pred_intensity"].append(float("nan"))
        records.append({"sample_id": s["sample_id"], "au": s["au"],
                        "y_true": s["binary_label"], "y_pred": y_pred})

    metrics = compute_all_au_metrics(per_au, BENCHMARK_AUS)
    print_results_table(metrics, f"{baseline} | {regime}")
    result = {"model": baseline, "regime": regime, "metrics": metrics, "records": records}
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Saved → {output_path}")
    return result
