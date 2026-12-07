"""The released model outputs reproduce the paper's tables (CPU only, ~1 min)."""

import json
from pathlib import Path

import pytest

from facs_bench import tables
from facs_bench.constants import BENCHMARK_AUS, REGIME_NAMES
from facs_bench.io import detection_path, load_result
from facs_bench.metrics import compute_f1
from facs_bench.models import OPEN_MODELS
from facs_bench.paths import REPO_ROOT

ROOT = REPO_ROOT / "outputs" / "paper"
EXPECTED = json.load(open(Path(__file__).parent / "expected" / "table1.json"))
COLUMNS = ["solo_subtle", "solo_salient", "knowledge", "grounding_subtle", "grounding_salient",
           "reference_subtle", "reference_salient", "readout_subtle", "readout_salient"]

pytestmark = pytest.mark.skipif(not ROOT.exists(), reason="released outputs not present")


def test_table1():
    t1 = tables.table1(ROOT)
    for model, expected in EXPECTED.items():
        if model.startswith("_"):
            continue
        tol = 0.06 if model == "gemini-3.5-flash" else 0.011      # see the note in table1.json
        for col, exp in zip(COLUMNS, expected):
            got = t1[model][col]
            if exp is None:
                assert got is None
            else:
                assert abs(got - exp) <= tol, f"{model} {col}: {got:.3f} vs paper {exp}"


def test_readout_summary():
    from facs_bench.readout.gap_table import build
    gap = build(root=ROOT, verbose=False, out_path=str(ROOT / "readout" / "gap_table.json"))
    mean = lambda regime: sum(100 * r["delta"] for r in gap[regime].values()) / len(gap[regime])
    assert len(gap["subtle"]) == len(gap["salient"]) == 15
    assert abs(mean("subtle") - 5.31) < 0.01 and abs(mean("salient") - 20.40) < 0.01
    assert sum(r["delta"] > 0 for r in gap["salient"].values()) == 15
    assert sum(r["delta"] > 0 for r in gap["subtle"].values()) == 14


def test_table3_means():
    t3 = tables.table3(ROOT)
    mean = lambda k: sum(r[k] for r in t3.values()) / len(t3)
    assert abs(mean("grounding_wo") - 42.33) < 0.02 and abs(mean("grounding_w") - 76.42) < 0.02
    assert abs(mean("solo_wo") - 34.29) < 0.02 and abs(mean("solo_w") - 41.41) < 0.02
    assert abs(mean("knowledge_wo") - 39.58) < 0.02 and abs(mean("knowledge_w") - 99.41) < 0.02


@pytest.mark.parametrize("condition", ["solo", "reference", "mismatched"])
def test_stored_metrics_match_records(condition):
    """F1 recomputed from the released per-sample records equals the stored metric."""
    for model in OPEN_MODELS:
        for regime in REGIME_NAMES:
            res = load_result(detection_path(condition, model, regime, root=ROOT))
            by_au = {au: ([], []) for au in BENCHMARK_AUS}
            for r in res["records"]:
                by_au[r["au"]][0].append(r["y_true"]); by_au[r["au"]][1].append(r["y_pred"])
            for au, (yt, yp) in by_au.items():
                assert abs(compute_f1(yt, yp)["f1"] - res["metrics"]["per_au"][au]["f1"]) < 1e-9


def test_records_align_with_benchmark():
    for regime in REGIME_NAMES:
        bench = json.load(open(REPO_ROOT / "data" / "benchmark" / f"{regime}_test.json"))["samples"]
        res = load_result(detection_path("solo", "qwen2.5-vl-7b", regime, root=ROOT))
        assert [r["sample_id"] for r in res["records"]] == [s["sample_id"] for s in bench]
        assert [r["y_true"] for r in res["records"]] == [s["binary_label"] for s in bench]
