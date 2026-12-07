"""Benchmark constants: AUs, activation regimes, AU definitions, subject splits."""

# 14 benchmark AUs (the union of the intensity-annotated AUs of the three datasets).
BENCHMARK_AUS = [
    "AU1", "AU2", "AU4", "AU5", "AU6", "AU9", "AU10",
    "AU12", "AU14", "AU15", "AU17", "AU20", "AU25", "AU26",
]

DATASETS = ["disfa", "bp4d", "bp4dplus"]

# Intensity-annotated AUs of each source dataset that FACS-Bench uses, both for
# sampling image-AU pairs and for selecting neutral references.
#
# NOTE (benchmark v1.0): BP4D+ also provides AU6 intensity labels, but they were
# not read when the benchmark was built. Consequently (i) no AU6 pair comes from
# BP4D+ and (ii) BP4D+ neutral references minimise the summed intensity of
# AU10/12/14/17 only. The lists below describe the benchmark as released and
# evaluated; do not add "AU6" to "bp4dplus" if you want to reproduce it.
AU_WITH_INTENSITY = {
    "disfa":    ["AU1", "AU2", "AU4", "AU5", "AU6", "AU9",
                 "AU12", "AU15", "AU17", "AU20", "AU25", "AU26"],
    "bp4d":     ["AU6", "AU10", "AU12", "AU14", "AU17"],
    "bp4dplus": ["AU10", "AU12", "AU14", "AU17"],
}

# Source dataset(s) each benchmark AU is sampled from.
AU_SOURCES = {
    "AU1":  ["disfa"],
    "AU2":  ["disfa"],
    "AU4":  ["disfa"],
    "AU5":  ["disfa"],
    "AU6":  ["disfa", "bp4d"],              # see the note above
    "AU9":  ["disfa"],
    "AU10": ["bp4d", "bp4dplus"],
    "AU12": ["disfa", "bp4d", "bp4dplus"],
    "AU14": ["bp4d", "bp4dplus"],
    "AU15": ["disfa"],
    "AU17": ["disfa", "bp4d", "bp4dplus"],
    "AU20": ["disfa"],
    "AU25": ["disfa"],
    "AU26": ["disfa"],
}

# Activation regimes. Positives are frames whose intensity of the queried AU lies
# in [intensity_min, intensity_max]; negatives always have intensity 0.
REGIMES = {
    "subtle":  {"intensity_min": 1, "intensity_max": 2, "name": "Subtle"},
    "salient": {"intensity_min": 3, "intensity_max": 5, "name": "Salient"},
}
REGIME_NAMES = list(REGIMES)          # ["subtle", "salient"] — order matters for sampling
SPLITS = ["train", "test"]

FACS_LEVEL = {
    0: "None",
    1: "A-Trace",
    2: "B-Slight",
    3: "C-Marked",
    4: "D-Severe",
    5: "E-Maximum",
}

# Canonical AU definitions supplied to the model in the "w/ Def." conditions.
AU_DESCRIPTIONS = {
    "AU1":  "Inner Brow Raise: medial frontalis contracts, pulling inner brow upward",
    "AU2":  "Outer Brow Raise: lateral frontalis contracts, pulling outer brow upward",
    "AU4":  "Brow Lowerer: corrugator supercilii contracts, pulling brows down and together",
    "AU5":  "Upper Lid Raiser: levator palpebrae superioris contracts, widening eye aperture",
    "AU6":  "Cheek Raiser: orbicularis oculi (orbital) contracts, raising cheek",
    "AU9":  "Nose Wrinkler: levator labii superioris alaeque nasi contracts",
    "AU10": "Upper Lip Raiser: levator labii superioris contracts, raising upper lip",
    "AU12": "Lip Corner Puller: zygomaticus major contracts, pulling corners up and back",
    "AU14": "Dimpler: buccinator contracts, creating cheek dimple",
    "AU15": "Lip Corner Depressor: depressor anguli oris contracts",
    "AU17": "Chin Raiser: mentalis contracts, pushing chin skin upward",
    "AU20": "Lip Stretcher: risorius contracts, stretching lip corners horizontally",
    "AU25": "Lips Part: depressor labii relaxes, lips separate",
    "AU26": "Jaw Drop: masseter relaxes, jaw drops",
}

# ── Subject-disjoint train/test splits ────────────────────────────────────────
# DISFA: 27 subjects (22 train / 5 test)
_DISFA_TRAIN = [
    "SN001", "SN002", "SN003", "SN004", "SN005", "SN006", "SN007", "SN008",
    "SN009", "SN010", "SN011", "SN012", "SN013", "SN016", "SN017", "SN018",
    "SN021", "SN023", "SN024", "SN025", "SN026", "SN027",
]
_DISFA_TEST = ["SN028", "SN029", "SN030", "SN031", "SN032"]

# BP4D: 41 subjects (33 train / 8 test)
_BP4D_ALL = [
    "F001", "F002", "F003", "F004", "F005", "F006", "F007", "F008", "F009",
    "F010", "F011", "F012", "F013", "F014", "F015", "F016", "F017", "F018",
    "F019", "F020", "F021", "F022", "F023",
    "M001", "M002", "M003", "M004", "M005", "M006", "M007", "M008", "M009",
    "M010", "M011", "M012", "M013", "M014", "M015", "M016", "M017", "M018",
]
_BP4D_TEST = ["F021", "F022", "F023", "M016", "M017", "M018", "M001", "M002"]

# BP4D+: 140 subjects (132 train / 8 test)
_BP4DPLUS_ALL = (
    [f"F{i:03d}" for i in range(1, 83)] + [f"M{i:03d}" for i in range(1, 59)]
)
_BP4DPLUS_TEST = [
    "F079", "F080", "F081", "F082",
    "M055", "M056", "M057", "M058",
]

SUBJECT_SPLITS = {
    "disfa": {
        "train": _DISFA_TRAIN,
        "test":  _DISFA_TEST,
    },
    "bp4d": {
        "train": [s for s in _BP4D_ALL if s not in _BP4D_TEST],
        "test":  _BP4D_TEST,
    },
    "bp4dplus": {
        "train": [s for s in _BP4DPLUS_ALL if s not in _BP4DPLUS_TEST],
        "test":  _BP4DPLUS_TEST,
    },
}
