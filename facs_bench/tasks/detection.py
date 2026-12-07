"""Solo / Reference diagnosis: zero-shot AU detection.

Conditions (all yes/no, greedy decoding):
  solo        [target]                    + prompt
  reference   [matched neutral, target]   + prompt   (same subject)
  mismatched  [other subject's neutral, target] + the same prompt as `reference`

`use_def=False` withholds the AU definition and gives only the bare AU code
(the "w/o Def." ablation).
"""

import json
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from facs_bench.constants import AU_DESCRIPTIONS, BENCHMARK_AUS
from facs_bench.data.benchmark import ImageStore, load_benchmark_file, load_mismatched_references
from facs_bench.metrics import compute_all_au_metrics, print_results_table
from facs_bench.models import NO_THINKING_MODELS
from facs_bench.parsing import parse_yes_no
from facs_bench.vlm import VLM

CONDITIONS = ("solo", "reference", "mismatched")

PROMPT_REFERENCE = (
    "You are given two face images: the first is a NEUTRAL reference face, "
    "the second is the TARGET face.\n"
    "Determine whether the TARGET face shows the following facial action:\n"
    "{au_desc}\n"
    "Compare the target against the neutral reference.\n"
    "Answer with a single word: yes or no."
)

PROMPT_SOLO = (
    "You are given a face image.\n"
    "Determine whether the face shows the following facial action:\n"
    "{au_desc}\n"
    "Answer with a single word: yes or no."
)

PROMPT_REFERENCE_NO_DEF = (
    "You are given two face images: the first is a NEUTRAL reference face, "
    "the second is the TARGET face.\n"
    "Determine whether the TARGET face shows {au}.\n"
    "Compare the target against the neutral reference.\n"
    "Answer with a single word: yes or no."
)

PROMPT_SOLO_NO_DEF = (
    "You are given a face image.\n"
    "Determine whether the face shows {au}.\n"
    "Answer with a single word: yes or no."
)


def build_prompt(au: str, with_reference: bool, use_def: bool = True) -> str:
    if with_reference:
        return (PROMPT_REFERENCE.format(au_desc=AU_DESCRIPTIONS[au]) if use_def
                else PROMPT_REFERENCE_NO_DEF.format(au=au))
    return (PROMPT_SOLO.format(au_desc=AU_DESCRIPTIONS[au]) if use_def
            else PROMPT_SOLO_NO_DEF.format(au=au))


def build_messages(
    au: str,
    with_reference: bool,
    target_img: Image.Image,
    neutral_img: "Image.Image | None",
    use_def: bool = True,
) -> tuple[list[dict], list[Image.Image]]:
    """Single user turn; the neutral image precedes the target."""
    prompt = build_prompt(au, with_reference, use_def)
    images = [neutral_img, target_img] if with_reference else [target_img]
    content = [{"type": "image", "image": img} for img in images]
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}], images


class DetectionEvaluator:
    """Run one VLM on a benchmark file under the Solo / Reference conditions."""

    def __init__(
        self,
        model_key: str,
        device_map: str = "auto",
        max_new_tokens: int = 16,
        use_def: bool = True,
        limit: "int | None" = None,
        vlm: "VLM | None" = None,
    ):
        self.model_key = model_key
        self.max_new_tokens = max_new_tokens
        self.use_def = use_def
        self.limit = limit
        self.vlm = vlm if vlm is not None else VLM(model_key, device_map=device_map)

    def _respond(self, au: str, with_reference: bool, target_img, neutral_img) -> str:
        if self.vlm.is_internvl:
            prompt = build_prompt(au, with_reference, self.use_def)
            if with_reference:
                pv = self.vlm.internvl_pixel_values(neutral_img, target_img)
                question = "<image>\n<image>\n" + prompt
            else:
                pv = self.vlm.internvl_pixel_values(target_img)
                question = "<image>\n" + prompt
            return self.vlm.chat_internvl(pv, question, self.max_new_tokens)

        messages, images = build_messages(au, with_reference, target_img, neutral_img, self.use_def)
        enable_thinking = False if self.model_key in NO_THINKING_MODELS else None
        return self.vlm.generate(messages, images, self.max_new_tokens, enable_thinking=enable_thinking)

    def evaluate(
        self,
        json_path: str,
        condition: str = "solo",
        output_path: "str | None" = None,
    ) -> dict:
        """Evaluate one condition; returns per-AU metrics and mean F1."""
        assert condition in CONDITIONS, condition
        data = load_benchmark_file(json_path)
        samples = data["samples"][: self.limit] if self.limit else data["samples"]
        regime, split = data["meta"]["regime"], data["meta"]["split"]
        with_reference = condition != "solo"
        mismatched = load_mismatched_references(regime) if condition == "mismatched" else None

        store = ImageStore()
        predictions = {
            au: {"y_true_binary": [], "y_pred_binary": [],
                 "y_true_intensity": [], "y_pred_intensity": []}
            for au in BENCHMARK_AUS
        }
        records = []
        desc = f"{self.model_key} | {regime}/{split} | {condition}" + ("" if self.use_def else " | no-def")

        for sample in tqdm(samples, desc=desc):
            target_img = store.target(sample)
            neutral_img = None
            if with_reference:
                neutral_key = (mismatched[sample["sample_id"]]["neutral_frame_key"]
                               if mismatched is not None else sample["neutral_frame_key"])
                neutral_img = store.read(sample["neutral_lmdb_path"], neutral_key)

            response = self._respond(sample["au"], with_reference, target_img, neutral_img)
            pred = parse_yes_no(response)

            au = sample["au"]
            predictions[au]["y_true_binary"].append(sample["binary_label"])
            predictions[au]["y_pred_binary"].append(pred)
            predictions[au]["y_true_intensity"].append(float(sample["intensity"]))
            predictions[au]["y_pred_intensity"].append(float(pred) * 3.0)
            records.append({
                "sample_id": sample["sample_id"],
                "au": au,
                "y_true": sample["binary_label"],
                "y_pred": pred,
                "response": response,
            })
        store.close()

        total = sum(len(p["y_pred_binary"]) for p in predictions.values())
        yes_rate = (sum(sum(p["y_pred_binary"]) for p in predictions.values()) / total
                    if total else float("nan"))
        metrics = compute_all_au_metrics(
            {au: p for au, p in predictions.items() if p["y_true_binary"]}, BENCHMARK_AUS)
        print_results_table(metrics, title=desc)
        print(f"  yes-rate: {yes_rate:.3f}  (positive rate of the benchmark = 0.25)")

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump({
                    "model": self.model_key,
                    "regime": regime,
                    "split": split,
                    "condition": condition,
                    "use_def": self.use_def,
                    "yes_rate": yes_rate,
                    "metrics": metrics,
                    "records": records,
                }, f, indent=2)
            print(f"Saved → {output_path}")
        return metrics
