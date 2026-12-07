"""Grounding diagnosis: which of four boxed facial regions belongs to the AU?

For each test image-AU pair, four landmark-derived AU region boxes are drawn on
the face and labelled A-D. The correct option is the canonical region of the
queried AU; the three distractors are regions of other AUs with low overlap.
Metric: accuracy (chance = 25%).

The option assignment of the released benchmark is frozen in
data/benchmark/grounding_options_{regime}.json and shared by all models. For any
other benchmark-style file the same deterministic procedure generates it on the
fly (`select_distractors` + `shuffle_options`, seeded per sample).
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from facs_bench.constants import AU_DESCRIPTIONS, BENCHMARK_AUS, REGIMES
from facs_bench.data.benchmark import (
    ImageStore, frame_id, load_benchmark_file, load_grounding_options, load_landmark_boxes,
)
from facs_bench.models import NO_THINKING_MODELS
from facs_bench.parsing import parse_choice_last
from facs_bench.vlm import VLM

IOU_THRESHOLDS = [0.15, 0.30, 0.50]
BOX_THICKNESS = 4
LABEL_FONT_SIZE = 20

BOX_COLORS = [
    (30,  144, 255),   # A: blue
    (255, 140,   0),   # B: orange
    (148,   0, 211),   # C: purple
    (  0, 168, 168),   # D: teal
]
LABELS = ["A", "B", "C", "D"]

PROMPT_TEMPLATE = (
    "You are given a face image with four regions highlighted and labeled A, B, C, and D.\n"
    "Which labeled region is most relevant to the following facial action?\n\n"
    "  {au_desc}\n\n"
    "Answer with a single letter: A, B, C, or D."
)

# "w/o Def." ablation: only the bare AU code.
PROMPT_TEMPLATE_NO_DEF = (
    "You are given a face image with four regions highlighted and labeled A, B, C, and D.\n"
    "Which labeled region is most relevant to {au}?\n\n"
    "Answer with a single letter: A, B, C, or D."
)


def build_prompt(au: str, use_def: bool = True) -> str:
    return (PROMPT_TEMPLATE.format(au_desc=AU_DESCRIPTIONS[au]) if use_def
            else PROMPT_TEMPLATE_NO_DEF.format(au=au))


# ── Overlap + distractor selection ─────────────────────────────────────────────

def overlap(b1: list, b2: list) -> float:
    """max(IoU, containment): catches partial overlap and a small box inside a large one."""
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0.0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return max(inter / (a1 + a2 - inter), inter / min(a1, a2))


def select_distractors(frame_boxes: dict, correct_au: str, sample_id: str, n: int = 3) -> list[str]:
    """Pick n distractor AUs whose boxes overlap little with the correct box and
    with each other. The overlap threshold is relaxed progressively; the choice is
    deterministic given `sample_id`."""
    correct_box = frame_boxes[correct_au]
    seed = int(hashlib.md5(sample_id.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    selected: list[str] = []
    for thresh in IOU_THRESHOLDS:
        pool = [
            au for au in BENCHMARK_AUS
            if au != correct_au
            and au in frame_boxes
            and overlap(correct_box, frame_boxes[au]) < thresh
        ]
        if len(pool) < n:
            continue

        # Pass 1: greedy, also requiring low mutual overlap among distractors.
        mutual_thresh = min(thresh * 3, 0.60)
        pool_shuffled = [pool[i] for i in rng.permutation(len(pool))]
        selected = []
        for cand in pool_shuffled:
            if all(overlap(frame_boxes[cand], frame_boxes[s]) < mutual_thresh for s in selected):
                selected.append(cand)
            if len(selected) >= n:
                return selected

        # Pass 2: mutual constraint infeasible — take the most spread-out triple.
        best, best_score = pool_shuffled[:n], float("inf")
        for i in range(len(pool)):
            for j in range(i + 1, len(pool)):
                for k in range(j + 1, len(pool)):
                    tri = [pool[i], pool[j], pool[k]]
                    score = sum(
                        overlap(frame_boxes[tri[a]], frame_boxes[tri[b]])
                        for a in range(3) for b in range(a + 1, 3)
                    )
                    if score < best_score:
                        best_score, best = score, tri
        return best
    return selected


def shuffle_options(correct_au: str, distractors: list[str], sample_id: str) -> tuple[list[str], str]:
    """Order [correct + 3 distractors] deterministically; return (AUs for A-D, correct letter)."""
    options = [correct_au] + distractors
    seed = int(hashlib.md5((sample_id + "_ord").encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    ordered = [options[i] for i in rng.permutation(4)]
    return ordered, LABELS[ordered.index(correct_au)]


def make_options(frame_boxes: dict, au: str, sample_id: str) -> "tuple[list[str], str] | None":
    distractors = select_distractors(frame_boxes, au, sample_id)
    if len(distractors) < 3:
        return None
    return shuffle_options(au, distractors, sample_id)


# ── Rendering ──────────────────────────────────────────────────────────────────

_FONT = None


def label_font() -> ImageFont.FreeTypeFont:
    """DejaVu Sans Bold at LABEL_FONT_SIZE — the font of the reported experiments.

    The copy bundled with matplotlib (DejaVu 2.37) is used so that the rendered
    options are identical on every machine, independent of installed system fonts.
    """
    global _FONT
    if _FONT is None:
        import matplotlib
        path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
        _FONT = ImageFont.truetype(str(path), LABEL_FONT_SIZE)
    return _FONT


def draw_labeled_boxes(img: Image.Image, au_options: list[str], frame_boxes: dict) -> Image.Image:
    """Draw the four option boxes with letter badges (DejaVu Sans Bold, 20 px)."""
    img = img.copy()
    w, h = img.size
    draw = ImageDraw.Draw(img)
    font = label_font()
    badge = LABEL_FONT_SIZE + 6

    for label, au, color in zip(LABELS, au_options, BOX_COLORS):
        if au not in frame_boxes:
            continue
        bx = frame_boxes[au]
        x1 = int(bx[0] * w); y1 = int(bx[1] * h)
        x2 = int(bx[2] * w); y2 = int(bx[3] * h)

        for t in range(BOX_THICKNESS):
            draw.rectangle([x1 + t, y1 + t, x2 - t, y2 - t], outline=color)

        # Badge above the box's top edge; inside the box if too close to the image top.
        if y1 >= badge + 2:
            by1, by2 = y1 - badge, y1
        else:
            by1, by2 = y1, y1 + badge
        draw.rectangle([x1, by1, x1 + badge, by2], fill=color)
        draw.text((x1 + 3, by1 + 3), label, fill=(255, 255, 255), font=font)
    return img


def iter_grounding_items(json_path: str, landmark_json: "str | None" = None):
    """Yield (sample, au_options, correct_label, frame_boxes) for every usable
    sample of a benchmark file; samples without landmarks are skipped."""
    data = load_benchmark_file(json_path)
    regime = data["meta"]["regime"]
    boxes, failed = load_landmark_boxes(landmark_json)
    frozen = load_grounding_options(regime) if (regime in REGIMES and landmark_json is None) else None

    for sample in data["samples"]:
        fid = frame_id(sample)
        if fid in failed:
            continue
        frame_boxes = boxes.get(fid, {})
        au = sample["au"]
        if au not in frame_boxes:
            continue
        if frozen is not None:
            item = frozen.get(sample["sample_id"])
            if item is None:
                continue
            au_options = [item["options"][l] for l in LABELS]
            correct_label = item["answer"]
        else:
            made = make_options(frame_boxes, au, sample["sample_id"])
            if made is None:
                continue
            au_options, correct_label = made
        yield sample, au_options, correct_label, frame_boxes


def summarize_records(records: list[dict]) -> dict:
    per_au = {au: {"correct": 0, "total": 0} for au in BENCHMARK_AUS}
    for r in records:
        per_au[r["au"]]["total"] += 1
        per_au[r["au"]]["correct"] += int(r["correct"])
    per_au_acc = {
        au: {"accuracy": v["correct"] / v["total"], "correct": v["correct"], "total": v["total"]}
        for au, v in per_au.items() if v["total"] > 0
    }
    n_correct = sum(v["correct"] for v in per_au_acc.values())
    n_total = sum(v["total"] for v in per_au_acc.values())
    return {
        "overall_accuracy": n_correct / n_total if n_total else float("nan"),
        "per_au": per_au_acc,
    }


# ── Evaluator ──────────────────────────────────────────────────────────────────

class GroundingEvaluator:
    def __init__(self, model_key: str, max_new_tokens: int = 16, use_def: bool = True,
                 limit: "int | None" = None, vlm: "VLM | None" = None):
        self.model_key = model_key
        self.max_new_tokens = max_new_tokens
        self.use_def = use_def
        self.limit = limit
        self.vlm = vlm if vlm is not None else VLM(model_key)

    def _respond(self, img: Image.Image, prompt: str) -> str:
        if self.vlm.is_internvl:
            pv = self.vlm.internvl_pixel_values(img)
            return self.vlm.chat_internvl(pv, "<image>\n" + prompt, self.max_new_tokens)

        max_tok = self.max_new_tokens
        enable_thinking = None
        if self.model_key in NO_THINKING_MODELS:
            # A 4-choice MCQ needs a direct letter, not chain-of-thought.
            enable_thinking = False
            max_tok = max(self.max_new_tokens, 32)
        if self.model_key == "medgemma-27b":
            max_tok = max(max_tok, 128)   # verbose: explains before giving the letter
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text",  "text":  prompt},
        ]}]
        return self.vlm.generate(messages, [img], max_tok, enable_thinking=enable_thinking)

    def evaluate(self, json_path: str, output_path: "str | None" = None,
                 landmark_json: "str | None" = None) -> dict:
        regime = load_benchmark_file(json_path)["meta"]["regime"]
        items = list(iter_grounding_items(json_path, landmark_json))
        if self.limit:
            items = items[: self.limit]

        store = ImageStore()
        records: list[dict] = []
        desc = f"{self.model_key} | {regime} | grounding" + ("" if self.use_def else " | no-def")
        for sample, au_options, correct_label, frame_boxes in tqdm(items, desc=desc):
            au = sample["au"]
            labeled_img = draw_labeled_boxes(store.target(sample), au_options, frame_boxes)
            response = self._respond(labeled_img, build_prompt(au, self.use_def))
            pred = parse_choice_last(response)
            records.append({
                "sample_id":     sample["sample_id"],
                "au":            au,
                "au_options":    dict(zip(LABELS, au_options)),
                "correct_label": correct_label,
                "pred_label":    pred,
                "correct":       pred == correct_label,
                "response":      response,
            })
        store.close()

        summary = summarize_records(records)
        print(f"{desc}: accuracy = {summary['overall_accuracy']:.3f}  "
              f"(n = {len(records)}, chance = 0.250)")
        result = {
            "model":    self.model_key,
            "task":     "grounding",
            "use_def":  self.use_def,
            "regime":   regime,
            **summary,
            "records":  records,
        }
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(result, f, indent=2)
            print(f"Saved → {output_path}")
        return result
