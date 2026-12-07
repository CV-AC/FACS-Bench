"""Knowledge diagnosis: text-only FACS multiple-choice questions.

For each AU the model sees a 4-choice question; no image is provided.

  description (Table 1)          stem: AU code only; options: AU action names
  muscle      (appendix)         stem: AU code only; options: facial muscles
  region      (Table 3, w/ Def.) stem: AU code + definition; options: facial regions

Each AU is asked under 4 cyclic rotations of the options (correct answer once at
each of A-D); the score of an AU is the fraction of rotations answered correctly
and Knowledge accuracy is the mean over the 14 AUs.
"""

import json
from pathlib import Path

import torch

from facs_bench.constants import AU_DESCRIPTIONS, BENCHMARK_AUS
from facs_bench.models import NO_THINKING_MODELS
from facs_bench.parsing import parse_choice_first
from facs_bench.vlm import VLM

N_ROTATIONS = 4

# ── Facial muscle vocabulary ─────────────────────────────────────────────────

MUSCLES = {
    "frontalis_medial":      "Medial frontalis (pars medialis)",
    "frontalis_lateral":     "Lateral frontalis (pars lateralis)",
    "corrugator":            "Corrugator supercilii",
    "procerus":              "Procerus",
    "depressor_supercilii":  "Depressor supercilii",
    "levator_palpebrae":     "Levator palpebrae superioris",
    "orbicularis_oculi":     "Orbicularis oculi (orbital part)",
    "levator_labii_alaeque": "Levator labii superioris alaeque nasi",
    "levator_labii":         "Levator labii superioris",
    "zygomaticus_major":     "Zygomaticus major",
    "zygomaticus_minor":     "Zygomaticus minor",
    "buccinator":            "Buccinator",
    "risorius":              "Risorius",
    "depressor_anguli_oris": "Depressor anguli oris",
    "mentalis":              "Mentalis",
    "depressor_labii":       "Depressor labii inferioris",
    "orbicularis_oris":      "Orbicularis oris",
    "masseter":              "Masseter",
    "temporalis":            "Temporalis",
    "pterygoid":             "Lateral pterygoid",
    "platysma":              "Platysma",
    "nasalis":               "Nasalis",
}

# Correct muscle + 3 plausible (anatomically adjacent) muscle distractors per AU.
# The stem gives ONLY the AU code, so options carry no lexical overlap with it.
AU_MUSCLE: dict[str, dict] = {
    "AU1":  {"correct": "frontalis_medial",      "distractors": ["frontalis_lateral",     "corrugator",           "procerus"]},
    "AU2":  {"correct": "frontalis_lateral",     "distractors": ["frontalis_medial",      "corrugator",           "orbicularis_oculi"]},
    "AU4":  {"correct": "corrugator",            "distractors": ["procerus",              "depressor_supercilii", "frontalis_medial"]},
    "AU5":  {"correct": "levator_palpebrae",     "distractors": ["orbicularis_oculi",     "frontalis_lateral",    "corrugator"]},
    "AU6":  {"correct": "orbicularis_oculi",     "distractors": ["zygomaticus_major",     "levator_labii",        "levator_palpebrae"]},
    "AU9":  {"correct": "levator_labii_alaeque", "distractors": ["nasalis",               "procerus",             "levator_labii"]},
    "AU10": {"correct": "levator_labii",         "distractors": ["levator_labii_alaeque", "zygomaticus_minor",    "zygomaticus_major"]},
    "AU12": {"correct": "zygomaticus_major",     "distractors": ["risorius",              "zygomaticus_minor",    "buccinator"]},
    "AU14": {"correct": "buccinator",            "distractors": ["risorius",              "zygomaticus_major",    "depressor_anguli_oris"]},
    "AU15": {"correct": "depressor_anguli_oris", "distractors": ["depressor_labii",       "mentalis",             "risorius"]},
    "AU17": {"correct": "mentalis",              "distractors": ["depressor_anguli_oris", "depressor_labii",      "orbicularis_oris"]},
    "AU20": {"correct": "risorius",              "distractors": ["platysma",              "buccinator",           "zygomaticus_major"]},
    "AU25": {"correct": "depressor_labii",       "distractors": ["orbicularis_oris",      "mentalis",             "depressor_anguli_oris"]},
    "AU26": {"correct": "masseter",              "distractors": ["temporalis",            "pterygoid",            "mentalis"]},
}

# ── AU description (common-name) vocabulary ───────────────────────────────────
# Full FACS AU name table; non-benchmark AUs (7/11/13/16/18/22/23/24) serve only
# as region-adjacent distractors so the task cannot be solved by coarse elimination.
DESCRIPTIONS = {
    "AU1":  "Inner Brow Raiser",
    "AU2":  "Outer Brow Raiser",
    "AU4":  "Brow Lowerer",
    "AU5":  "Upper Lid Raiser",
    "AU6":  "Cheek Raiser",
    "AU7":  "Lid Tightener",
    "AU9":  "Nose Wrinkler",
    "AU10": "Upper Lip Raiser",
    "AU11": "Nasolabial Deepener",
    "AU12": "Lip Corner Puller",
    "AU13": "Cheek Puffer",
    "AU14": "Dimpler",
    "AU15": "Lip Corner Depressor",
    "AU16": "Lower Lip Depressor",
    "AU17": "Chin Raiser",
    "AU18": "Lip Puckerer",
    "AU20": "Lip Stretcher",
    "AU22": "Lip Funneler",
    "AU23": "Lip Tightener",
    "AU24": "Lip Pressor",
    "AU25": "Lips Part",
    "AU26": "Jaw Drop",
}

# Correct AU description + 3 region-adjacent AU descriptions as distractors.
AU_DESC: dict[str, dict] = {
    "AU1":  {"correct": "AU1",  "distractors": ["AU2",  "AU4",  "AU5"]},
    "AU2":  {"correct": "AU2",  "distractors": ["AU1",  "AU4",  "AU7"]},
    "AU4":  {"correct": "AU4",  "distractors": ["AU1",  "AU2",  "AU9"]},
    "AU5":  {"correct": "AU5",  "distractors": ["AU7",  "AU6",  "AU2"]},
    "AU6":  {"correct": "AU6",  "distractors": ["AU7",  "AU5",  "AU13"]},
    "AU9":  {"correct": "AU9",  "distractors": ["AU4",  "AU10", "AU11"]},
    "AU10": {"correct": "AU10", "distractors": ["AU9",  "AU12", "AU11"]},
    "AU12": {"correct": "AU12", "distractors": ["AU15", "AU13", "AU20"]},
    "AU14": {"correct": "AU14", "distractors": ["AU12", "AU15", "AU20"]},
    "AU15": {"correct": "AU15", "distractors": ["AU12", "AU16", "AU17"]},
    "AU17": {"correct": "AU17", "distractors": ["AU15", "AU16", "AU24"]},
    "AU20": {"correct": "AU20", "distractors": ["AU12", "AU14", "AU18"]},
    "AU25": {"correct": "AU25", "distractors": ["AU26", "AU16", "AU22"]},
    "AU26": {"correct": "AU26", "distractors": ["AU25", "AU16", "AU17"]},
}

# ── Facial region vocabulary (w/ Def. condition) ─────────────────────────────

REGIONS = {
    "inner_brow":           "inner eyebrow",
    "outer_brow":           "outer eyebrow",
    "glabella":             "glabella (between the eyebrows)",
    "upper_eyelid":         "upper eyelid",
    "infraorbital_cheek":   "infraorbital cheek (below the eye)",
    "nasal_alar":           "nasal alar (side of the nose)",
    "upper_lip":            "upper lip",
    "lip_corner":           "lip corner",
    "mouth_corner_dimple":  "mouth corner dimple area",
    "mouth_corner_lateral": "lateral lip corners",
    "interlabial_gap":      "interlabial gap (between the lips)",
    "chin_mentalis":        "chin (mentalis area)",
    "jaw":                  "jaw",
}

AU_REGION: dict[str, dict] = {
    "AU1":  {"correct": "inner_brow",           "distractors": ["upper_lip",     "upper_eyelid",       "infraorbital_cheek"]},
    "AU2":  {"correct": "outer_brow",           "distractors": ["upper_eyelid",  "inner_brow",         "jaw"]},
    "AU4":  {"correct": "glabella",             "distractors": ["jaw",           "mouth_corner_dimple", "upper_lip"]},
    "AU5":  {"correct": "upper_eyelid",         "distractors": ["chin_mentalis", "inner_brow",         "glabella"]},
    "AU6":  {"correct": "infraorbital_cheek",   "distractors": ["chin_mentalis", "inner_brow",         "outer_brow"]},
    "AU9":  {"correct": "nasal_alar",           "distractors": ["upper_eyelid",  "interlabial_gap",    "inner_brow"]},
    "AU10": {"correct": "upper_lip",            "distractors": ["chin_mentalis", "nasal_alar",         "inner_brow"]},
    "AU12": {"correct": "lip_corner",           "distractors": ["chin_mentalis", "glabella",           "upper_lip"]},
    "AU14": {"correct": "mouth_corner_dimple",  "distractors": ["jaw",           "glabella",           "nasal_alar"]},
    "AU15": {"correct": "lip_corner",           "distractors": ["glabella",      "jaw",                "inner_brow"]},
    "AU17": {"correct": "chin_mentalis",        "distractors": ["glabella",      "inner_brow",         "interlabial_gap"]},
    "AU20": {"correct": "mouth_corner_lateral", "distractors": ["chin_mentalis", "inner_brow",         "glabella"]},
    "AU25": {"correct": "interlabial_gap",      "distractors": ["chin_mentalis", "infraorbital_cheek", "inner_brow"]},
    "AU26": {"correct": "jaw",                  "distractors": ["glabella",      "outer_brow",         "upper_lip"]},
}

_LABELS = ["A", "B", "C", "D"]

PROMPT_TEMPLATE_REGION = (
    "You are a FACS (Facial Action Coding System) expert.\n"
    "Which facial region is primarily involved in the following facial action?\n\n"
    "  {au}: {definition}\n\n"
    "Choose the single best answer.\n\n"
    "{options}\n\n"
    "Reply with only the letter of your answer (A, B, C, or D)."
)

PROMPT_TEMPLATE_MUSCLE = (
    "You are a FACS (Facial Action Coding System) expert.\n"
    "Which single facial muscle is primarily responsible for producing "
    "{au}?\n"
    "Choose the single best answer.\n\n"
    "{options}\n\n"
    "Reply with only the letter of your answer (A, B, C, or D)."
)

PROMPT_TEMPLATE_DESC = (
    "You are a FACS (Facial Action Coding System) expert.\n"
    "Which of the following best describes the facial action of {au}?\n"
    "Choose the single best answer.\n\n"
    "{options}\n\n"
    "Reply with only the letter of your answer (A, B, C, or D)."
)

# answer mode -> (option vocabulary, per-AU correct/distractor table, prompt template)
OPTION_SETS = {
    "muscle":      (MUSCLES,      AU_MUSCLE, PROMPT_TEMPLATE_MUSCLE),
    "description": (DESCRIPTIONS, AU_DESC,   PROMPT_TEMPLATE_DESC),
    "region":      (REGIONS,      AU_REGION, PROMPT_TEMPLATE_REGION),
}


# ── Question construction ────────────────────────────────────────────────────

def build_options(au: str, rotation: int, au_table: dict) -> tuple[list[str], str]:
    """(ordered option keys, correct letter). Rotation r puts the answer at position r."""
    mcq = au_table[au]
    ordered = [mcq["correct"]] + mcq["distractors"]
    n = len(ordered)
    rotated = [ordered[(i - rotation) % n] for i in range(n)]
    return rotated, _LABELS[rotated.index(mcq["correct"])]


def format_prompt(au: str, rotation: int, mode: str = "description") -> tuple[str, str]:
    """(prompt text, correct letter) for one AU / rotation."""
    vocab, au_table, template = OPTION_SETS[mode]
    option_keys, correct_label = build_options(au, rotation, au_table)
    options_str = "\n".join(
        f"  {_LABELS[i]}. {vocab[option_keys[i]]}" for i in range(len(option_keys))
    )
    prompt = template.format(au=au, options=options_str, definition=AU_DESCRIPTIONS.get(au, ""))
    return prompt, correct_label


def all_questions(mode: str = "description") -> list[dict]:
    """The 56 presented instances (14 AUs x 4 rotations)."""
    out = []
    for au in BENCHMARK_AUS:
        for rot in range(N_ROTATIONS):
            prompt, label = format_prompt(au, rot, mode)
            out.append({"au": au, "rotation": rot, "prompt": prompt, "correct_label": label})
    return out


def score_rotations(mode: str, per_au_rotations: dict[str, list[dict]]) -> dict:
    """Aggregate {au: [rotation results]} into the per-AU / overall accuracy dict."""
    per_au = {}
    for au, rotation_results in per_au_rotations.items():
        n_correct = sum(r["is_correct"] for r in rotation_results)
        per_au[au] = {
            "score":     n_correct / len(rotation_results),
            "correct":   OPTION_SETS[mode][1][au]["correct"],
            "rotations": rotation_results,
        }
    accuracy = sum(v["score"] for v in per_au.values()) / len(per_au)
    return {"accuracy": accuracy, "per_au": per_au}


# ── Evaluator ────────────────────────────────────────────────────────────────

class KnowledgeEvaluator:
    """Text-only FACS knowledge MCQ for one open-source VLM."""

    def __init__(self, model_key: str, mode: str = "description", vlm: "VLM | None" = None):
        self.model_key = model_key
        self.mode = mode
        self.vlm = vlm if vlm is not None else VLM(model_key)

    def _respond(self, prompt: str) -> str:
        if self.vlm.is_internvl:
            # InternVL's chat() requires pixel_values; a blank tile is passed and the
            # question contains no <image> placeholder, so the query is text-only.
            pixel_values = torch.zeros(1, 3, 448, 448, dtype=torch.bfloat16).to(self.vlm.device)
            return self.vlm.chat_internvl(pixel_values, prompt, max_new_tokens=8)

        messages = [{"role": "user", "content": prompt}]
        if self.model_key in NO_THINKING_MODELS:
            # A 4-choice MCQ needs a direct letter: thinking is disabled so that the
            # answer is not truncated inside the reasoning.
            return self.vlm.generate(messages, None, max_new_tokens=32, enable_thinking=False)
        return self.vlm.generate(messages, None, max_new_tokens=8)

    def evaluate(self, output_path: "str | None" = None) -> dict:
        per_au_rotations: dict[str, list[dict]] = {}
        for au in BENCHMARK_AUS:
            rotation_results = []
            for rot in range(N_ROTATIONS):
                prompt, correct_label = format_prompt(au, rot, self.mode)
                response = self._respond(prompt)
                predicted = parse_choice_first(response)
                rotation_results.append({
                    "rotation":      rot,
                    "correct_label": correct_label,
                    "predicted":     predicted,
                    "is_correct":    predicted == correct_label,
                    "raw_response":  response,
                })
            per_au_rotations[au] = rotation_results
            n_correct = sum(r["is_correct"] for r in rotation_results)
            print(f"  {au}: {n_correct}/{N_ROTATIONS} correct")

        result = {
            "model":    self.model_key,
            "task":     "knowledge",
            "mode":     self.mode,
            "with_def": self.mode == "region",
            **score_rotations(self.mode, per_au_rotations),
        }
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(result, f, indent=2)
            print(f"Saved → {output_path}  (accuracy={result['accuracy']:.3f})")
        return result
