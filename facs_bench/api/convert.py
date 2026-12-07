"""Turn raw API batch outputs into the standard FACS-Bench result files.

After conversion a closed-source model is indistinguishable, for every table and
figure script, from an open-source one:

  knowledge/{mode}/{model}.json, grounding/{model}/{regime}.json,
  solo|reference|mismatched/{model}/{regime}.json

Requests without a returned output (API errors) are omitted from the records, so
the metrics are computed on the answered requests only.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from facs_bench.constants import BENCHMARK_AUS
from facs_bench.io import detection_path, grounding_path, knowledge_path
from facs_bench.metrics import compute_f1
from facs_bench.parsing import parse_choice_last, parse_yes_no
from facs_bench.tasks.grounding import summarize_records
from facs_bench.tasks.knowledge import score_rotations


def parse_openai_line(d: dict):
    try:
        text = d["response"]["body"]["choices"][0]["message"]["content"]
    except Exception:
        text = ""
    return d.get("custom_id"), text or ""


def parse_gemini_line(d: dict):
    cid = d.get("key") or d.get("custom_id")
    try:
        resp = d.get("response", d)
        cand = resp["candidates"][0]
        text = "".join(p.get("text", "") for p in cand["content"]["parts"])
    except Exception:
        text = ""
    return cid, text or ""


def read_outputs(out_dir: Path, provider: str) -> dict:
    """{custom_id: response text} from every *.out.jsonl under out_dir."""
    parser = parse_openai_line if provider == "openai" else parse_gemini_line
    out = {}
    for f in sorted(Path(out_dir).glob("*.out.jsonl")):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    cid, text = parser(json.loads(line))
                    if cid:
                        out[cid] = text
    return out


def load_labels(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def detection_result(model: str, regime: str, condition: str, records: list[dict]) -> dict:
    predictions = {au: {"y_true_binary": [], "y_pred_binary": [],
                        "y_true_intensity": [], "y_pred_intensity": []} for au in BENCHMARK_AUS}
    for r in records:
        p = predictions[r["au"]]
        p["y_true_binary"].append(r["y_true"])
        p["y_pred_binary"].append(r["y_pred"])
    n = len(records)
    return {
        "model": model, "regime": regime, "split": "test", "condition": condition,
        "use_def": True,
        "yes_rate": sum(r["y_pred"] for r in records) / n if n else float("nan"),
        "metrics": binary_metrics(predictions),
        "records": records,
    }


def binary_metrics(predictions: dict) -> dict:
    """Per-AU F1 / precision / recall / BA and their means (no intensity metrics)."""
    per_au = {au: compute_f1(p["y_true_binary"], p["y_pred_binary"])
              for au, p in predictions.items() if p["y_true_binary"]}
    bas = [v["balanced_accuracy"] for v in per_au.values() if not np.isnan(v["balanced_accuracy"])]
    return {
        "per_au": per_au,
        "mean_f1": float(np.mean([v["f1"] for v in per_au.values()])) if per_au else float("nan"),
        "mean_ba": float(np.mean(bas)) if bas else float("nan"),
    }


def convert(labels: list[dict], outputs: dict, model: str, root=None, verbose: bool = True) -> dict:
    """Write the standard result files for `model`; return a short summary."""
    know = defaultdict(lambda: defaultdict(list))        # mode -> au -> rotation results
    ground = defaultdict(list)                           # regime -> records
    det = defaultdict(list)                              # (regime, condition) -> records
    n_missing = 0

    for lab in labels:
        if lab["id"] not in outputs:
            n_missing += 1
            continue
        text = outputs[lab["id"]]
        if lab["round"] == "knowledge":
            pred = parse_choice_last(text)
            know[lab["mode"]][lab["au"]].append({
                "rotation": lab.get("rotation", len(know[lab["mode"]][lab["au"]])),
                "correct_label": lab["correct"], "predicted": pred,
                "is_correct": pred == lab["correct"], "raw_response": text,
            })
        elif lab["round"] == "grounding":
            pred = parse_choice_last(text)
            ground[lab["regime"]].append({
                "sample_id": lab["sample_id"], "au": lab["au"],
                "au_options": lab.get("au_options"), "correct_label": lab["correct"],
                "pred_label": pred, "correct": pred == lab["correct"], "response": text,
            })
        elif lab["round"] == "detection":
            det[(lab["regime"], lab["condition"])].append({
                "sample_id": lab["sample_id"], "au": lab["au"],
                "y_true": lab["y_true"], "y_pred": parse_yes_no(text), "response": text,
            })

    summary = {"model": model, "n_outputs": len(outputs), "n_missing": n_missing}

    def dump(path: Path, obj: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(obj, f, indent=2)

    for mode, per_au in know.items():
        res = {"model": model, "task": "knowledge", "mode": mode, "with_def": False,
               **score_rotations(mode, per_au)}
        dump(knowledge_path(model, mode, root=root), res)
        summary[f"knowledge/{mode}"] = res["accuracy"]
    for regime, records in ground.items():
        res = {"model": model, "task": "grounding", "use_def": True, "regime": regime,
               **summarize_records(records), "records": records}
        dump(grounding_path(model, regime, root=root), res)
        summary[f"grounding/{regime}"] = res["overall_accuracy"]
    for (regime, cond), records in det.items():
        res = detection_result(model, regime, cond, records)
        dump(detection_path(cond, model, regime, root=root), res)
        summary[f"{cond}/{regime}"] = res["metrics"]["mean_f1"]

    if verbose:
        print(f"[{model}] {len(outputs)} outputs, {n_missing} requests without output")
        for k, v in summary.items():
            if "/" in k:
                print(f"  {k:<28} {100 * v:6.2f}")
    return summary
