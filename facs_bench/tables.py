"""Aggregate result files into the paper's tables.

All functions take the results root (a directory with the layout described in
facs_bench/io.py) and return plain dicts with values in percent.
"""

from facs_bench.constants import BENCHMARK_AUS, REGIME_NAMES
from facs_bench.io import detection_path, grounding_path, knowledge_path, load_result, mean_f1
from facs_bench.models import ALL_MODELS, OPEN_MODELS
from facs_bench.readout.gap_table import model_row

# Models of the AU-definition study (Table 3).
DEFINITION_STUDY_MODELS = [
    "internvl3.5-8b", "internvl3.5-14b", "internvl3.5-38b",
    "qwen2.5-vl-7b", "qwen2.5-vl-32b", "qwen2.5-vl-72b",
]


def _pct(x):
    return None if x is None else 100.0 * x


def detection_f1(condition: str, model: str, regime: str, root=None, use_def: bool = True):
    return _pct(mean_f1(load_result(detection_path(condition, model, regime, use_def, root))))


def knowledge_acc(model: str, root=None, mode: str = "description", with_def: bool = False):
    r = load_result(knowledge_path(model, mode, with_def, root))
    return None if r is None else _pct(r["accuracy"])


def grounding_acc(model: str, regime: str, root=None, use_def: bool = True):
    r = load_result(grounding_path(model, regime, use_def, root))
    return None if r is None else _pct(r["overall_accuracy"])


def table1(root=None, models=None) -> dict:
    """Table 1: Solo, Knowledge, Grounding, Reference, Readout per model."""
    out = {}
    for m in models or ALL_MODELS:
        row = {"knowledge": knowledge_acc(m, root)}
        for regime in REGIME_NAMES:
            row[f"solo_{regime}"] = detection_f1("solo", m, regime, root)
            row[f"grounding_{regime}"] = grounding_acc(m, regime, root)
            row[f"reference_{regime}"] = detection_f1("reference", m, regime, root)
            gap = model_row(m, regime, root) if m in OPEN_MODELS else None
            row[f"readout_{regime}"] = _pct(gap["delta"]) if gap else None
        if any(v is not None for v in row.values()):
            out[m] = row
    return out


def table2(root=None) -> dict:
    """Table 2 (supervised references): mean per-AU F1 of ResNet-50 / Swin-B under Solo."""
    from facs_bench.baselines.cnn import baseline_dir

    out = {}
    for arch in ("resnet50", "swin_b"):
        row = {regime: _pct(mean_f1(load_result(baseline_dir(arch, regime, root=root) / "test_results.json")))
               for regime in REGIME_NAMES}
        if any(v is not None for v in row.values()):
            out[arch] = row
    return out


def table3(root=None, models=None) -> dict:
    """Table 3: effect of the AU definition on Knowledge / Grounding / Solo
    (Grounding and Solo are averaged over the two regimes)."""
    def avg(vals):
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if len(vals) == len(REGIME_NAMES) else None

    out = {}
    for m in models or DEFINITION_STUDY_MODELS:
        out[m] = {
            "knowledge_wo": knowledge_acc(m, root),
            "knowledge_w": knowledge_acc(m, root, with_def=True),
            "grounding_wo": avg([grounding_acc(m, r, root, use_def=False) for r in REGIME_NAMES]),
            "grounding_w": avg([grounding_acc(m, r, root) for r in REGIME_NAMES]),
            "solo_wo": avg([detection_f1("solo", m, r, root, use_def=False) for r in REGIME_NAMES]),
            "solo_w": avg([detection_f1("solo", m, r, root) for r in REGIME_NAMES]),
        }
    return out


def reference_table(root=None, models=None) -> dict:
    """Solo / matched / mismatched F1 and the changes relative to Solo (Fig. 3)."""
    out = {}
    for m in models or ALL_MODELS:
        row = {}
        for regime in REGIME_NAMES:
            solo = detection_f1("solo", m, regime, root)
            mat = detection_f1("reference", m, regime, root)
            mis = detection_f1("mismatched", m, regime, root)
            row[regime] = {
                "solo": solo, "matched": mat, "mismatched": mis,
                "d_matched": None if None in (solo, mat) else mat - solo,
                "d_mismatched": None if None in (solo, mis) else mis - solo,
            }
        if any(v["solo"] is not None for v in row.values()):
            out[m] = row
    return out


def per_au_detection(condition: str, root=None, models=None, use_def: bool = True) -> dict:
    """{model: {regime: {au: F1 %}}} (appendix per-AU tables)."""
    out = {}
    for m in models or ALL_MODELS:
        for regime in REGIME_NAMES:
            r = load_result(detection_path(condition, m, regime, use_def, root))
            if r is None:
                continue
            per_au = r["metrics"]["per_au"]
            out.setdefault(m, {})[regime] = {au: _pct(per_au[au]["f1"]) for au in BENCHMARK_AUS if au in per_au}
    return out


def per_au_grounding(root=None, models=None, use_def: bool = True) -> dict:
    out = {}
    for m in models or ALL_MODELS:
        for regime in REGIME_NAMES:
            r = load_result(grounding_path(m, regime, use_def, root))
            if r is None:
                continue
            out.setdefault(m, {})[regime] = {au: _pct(v["accuracy"]) for au, v in r["per_au"].items()}
    return out


def per_au_knowledge(root=None, models=None, mode: str = "description") -> dict:
    out = {}
    for m in models or ALL_MODELS:
        r = load_result(knowledge_path(m, mode, root=root))
        if r is not None:
            out[m] = {au: _pct(v["score"]) for au, v in r["per_au"].items()}
    return out
