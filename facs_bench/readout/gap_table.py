"""Readout gap (the Readout columns of Table 1, and the data behind Fig. 4).

For every open-source model and activation regime, on the AUs both readers can
score:

    V(VLM)    null-adjusted information of the native VLM prediction   (bits)
    V(probe)  null-adjusted information of the linear probe's hard prediction
    gap       V(probe) - V(VLM)
    Delta     gap / H(y)        <- reported x100 in Table 1

The probe reads the difference between the target and matched-neutral features,
so the native VLM prediction is taken from the matched-**Reference** condition:
both readers see the same image pair. The same quantity against the Solo
prediction is stored as `gap_solo` / `delta_solo`.
"""

import json
from pathlib import Path

import numpy as np

from facs_bench.constants import REGIME_NAMES
from facs_bench.io import detection_path, probe_dir
from facs_bench.models import OPEN_MODELS
from facs_bench.paths import results_dir
from facs_bench.readout.vinfo import info_rows_from_json, net_per_au


def probe_predictions_path(model: str, regime: str, root=None) -> Path:
    return probe_dir(model, root) / f"{regime}_predictions.json"


def model_row(model: str, regime: str, root=None) -> "dict | None":
    ref = info_rows_from_json(detection_path("reference", model, regime, root=root))
    solo = info_rows_from_json(detection_path("solo", model, regime, root=root))
    probe = info_rows_from_json(probe_predictions_path(model, regime, root))
    if ref is None or probe is None:
        return None
    nr, nh = net_per_au(ref), net_per_au(probe)
    aus = sorted(set(nr) & set(nh))                 # only AUs both readers can score
    if not aus:
        return None
    v_ref = float(np.mean([nr[a] for a in aus]))
    v_probe = float(np.mean([nh[a] for a in aus]))
    v_solo = (float(np.mean([net_per_au(solo).get(a, np.nan) for a in aus]))
              if solo else float("nan"))
    hy = float(np.mean([ref[a]["hy"] for a in aus]))
    return {
        "n_au": len(aus), "hy": hy,
        "v_reference": v_ref, "v_solo": v_solo, "v_probe": v_probe,
        "gap": v_probe - v_ref, "delta": (v_probe - v_ref) / hy,
        "gap_solo": v_probe - v_solo, "delta_solo": (v_probe - v_solo) / hy,
        "probe_f1": float(np.mean([probe[a]["f1"] for a in aus])),
    }


def build(root=None, models: "list[str] | None" = None, out_path: "str | None" = None,
          verbose: bool = True) -> dict:
    models = models or OPEN_MODELS
    out: dict = {}
    for regime in REGIME_NAMES:
        rows = {m: r for m in models if (r := model_row(m, regime, root)) is not None}
        out[regime] = rows
        if not verbose or not rows:
            continue
        print(f"\n{'=' * 96}\n{regime.upper()} — null-adjusted information in bits; "
              f"gap = probe − VLM(Reference); Δ = gap / H(y)\n{'=' * 96}")
        print(f"{'model':<18}{'H(y)':>7}{'V(Ref.)':>9}{'V(Solo)':>9}{'V(probe)':>10}"
              f"{'gap':>8}{'Δ x100':>9}{'Δ(solo) x100':>14}")
        print("-" * 96)
        for m, r in rows.items():
            print(f"{m:<18}{r['hy']:>7.3f}{r['v_reference']:>9.3f}{r['v_solo']:>9.3f}"
                  f"{r['v_probe']:>10.3f}{r['gap']:>8.3f}{100 * r['delta']:>+9.2f}"
                  f"{100 * r['delta_solo']:>+14.2f}")
        print("-" * 96)
        for key, name in [("v_reference", "V(VLM, Ref.)"), ("v_probe", "V(probe)"), ("delta", "Δ")]:
            vals = np.array([r[key] for r in rows.values()])
            scale = 100 if key == "delta" else 1
            print(f"  {name:<14} mean {scale * vals.mean():+.3f}   "
                  f"[{scale * vals.min():+.3f}, {scale * vals.max():+.3f}]   (n = {len(vals)} models)")

    out_path = out_path or str(results_dir(root) / "readout" / "gap_table.json")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=2)
    if verbose:
        print(f"\nsaved {out_path}")
    return out
