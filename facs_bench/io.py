"""Result-file helpers and the results directory layout.

Layout under the results directory (default ./results, see facs_bench/paths.py):

  solo/{model}/{regime}.json                 Solo predictions            (w/ Def.)
  reference/{model}/{regime}.json            matched-reference predictions
  mismatched/{model}/{regime}.json           mismatched-reference predictions
  solo_no_def/, reference_no_def/, mismatched_no_def/   the same, w/o Def.
  knowledge/{mode}/{model}.json              mode: description | muscle
  knowledge/with_def/{model}.json            mode: region, the w/ Def. condition (Table 3)
  grounding/{model}/{regime}.json            Grounding (w/ Def.)
  grounding_no_def/{model}/{regime}.json
  readout/features/{model}/{regime}_{split}.npz        frozen visual features
  readout/probes/{model}/{regime}_probe.pkl            fitted probes
  readout/probes/{model}/{regime}_metrics.json         probe F1
  readout/probes/{model}/{regime}_predictions.json     probe hard predictions
  baselines/{regime}/{arch}/                 supervised CNN references

Released outputs are stored gzip-compressed (`*.json.gz`); `load_json` and
`find_result` handle both forms transparently.
"""

import gzip
import json
from pathlib import Path

from facs_bench.paths import results_dir


def load_json(path: "str | Path"):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path) as f:
        return json.load(f)


def find_result(path: "str | Path") -> "Path | None":
    """Return `path` or `path + '.gz'`, whichever exists."""
    path = Path(path)
    if path.exists():
        return path
    gz = path.with_name(path.name + ".gz")
    return gz if gz.exists() else None


def load_result(path: "str | Path"):
    found = find_result(path)
    return load_json(found) if found is not None else None


def detection_path(condition: str, model: str, regime: str, use_def: bool = True,
                   root: "str | Path | None" = None) -> Path:
    """condition: solo | reference | mismatched"""
    sub = condition if use_def else f"{condition}_no_def"
    return results_dir(root) / sub / model / f"{regime}.json"


def knowledge_path(model: str, mode: str = "description", with_def: bool = False,
                   root: "str | Path | None" = None) -> Path:
    sub = "with_def" if with_def else mode
    return results_dir(root) / "knowledge" / sub / f"{model}.json"


def grounding_path(model: str, regime: str, use_def: bool = True,
                   root: "str | Path | None" = None) -> Path:
    sub = "grounding" if use_def else "grounding_no_def"
    return results_dir(root) / sub / model / f"{regime}.json"


def feature_path(model: str, regime: str, split: str, root: "str | Path | None" = None) -> Path:
    return results_dir(root) / "readout" / "features" / model / f"{regime}_{split}.npz"


def probe_dir(model: str, root: "str | Path | None" = None) -> Path:
    return results_dir(root) / "readout" / "probes" / model


def mean_f1(result: "dict | None") -> "float | None":
    if result is None:
        return None
    return result.get("mean_f1") or result.get("metrics", {}).get("mean_f1")
