"""Build API batch files for the closed-source models (Gemini / GPT).

Emits, per provider, chunked JSONL batch-input files for Knowledge, Grounding and
Solo / Reference (matched + mismatched), plus `labels.jsonl` with the ground truth
of every request (keyed by `custom_id`). No API key is needed for this step; it
reads the benchmark, the image LMDBs and the landmark cache.

The questions, rendered images and option assignments are exactly those used for
the open-source models (the same functions build them). Readout is not available
for closed-source models because their internal representations are not exposed.

    # settings used in the paper
    python scripts/api/build_requests.py --providers gemini
    python scripts/api/build_requests.py --providers openai --openai-model gpt-5.4-mini \\
        --openai-detail high --chunk-size 300

    # cheap pipeline test: 50 samples per regime
    python scripts/api/build_requests.py --providers gemini --limit 50 --out-dir results/api_test

Then submit with run_gemini_batch.py / run_gemini_sync.py / run_openai_batch.py and
convert the outputs into standard result files with score.py.
"""

import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image

from facs_bench.constants import AU_DESCRIPTIONS, BENCHMARK_AUS, REGIME_NAMES
from facs_bench.data.benchmark import ImageStore, load_benchmark, load_mismatched_references
from facs_bench.paths import results_dir
from facs_bench.tasks.detection import PROMPT_REFERENCE, PROMPT_SOLO
from facs_bench.tasks.grounding import (
    LABELS as GR_LABELS, PROMPT_TEMPLATE as GROUNDING_PROMPT,
    draw_labeled_boxes, iter_grounding_items,
)
from facs_bench.tasks.knowledge import N_ROTATIONS, format_prompt as knowledge_prompt
from facs_bench.paths import benchmark_json

CONDITIONS = ["solo", "reference", "mismatched"]


def _encode(img: Image.Image, resize: int, quality: int) -> str:
    if resize and max(img.size) > resize:
        img = img.copy()
        img.thumbnail((resize, resize), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ── provider serializers ────────────────────────────────────────────────────────
def to_openai(spec: dict, model: str, detail: str, max_tokens: int,
              reasoning: bool = False) -> dict:
    content = [{"type": "text", "text": spec["prompt"]}]
    for b64 in spec["images"]:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": detail},
        })
    body = {"model": model, "messages": [{"role": "user", "content": content}]}
    if reasoning:
        # GPT-5 reasoning models: use max_completion_tokens (max_tokens is rejected),
        # reasoning_effort=none for a direct answer comparable to the non-reasoning
        # models ("minimal" is rejected by gpt-5.4-mini; it takes none/low/medium/high/xhigh),
        # and NO temperature (only the default is allowed). Keep the ceiling small:
        # the Batch API's enqueued-token cap (2M for gpt-5.4-mini) counts reserved
        # max_completion_tokens, so a large ceiling × 1500 requests/batch overflows it.
        # At reasoning_effort=none the answer is a few tokens (letter / yes-no), so 64
        # is ample. Raise this only if you also switch reasoning back on.
        body["max_completion_tokens"] = max(max_tokens, 64)
        body["reasoning_effort"] = "none"
    else:
        body["max_tokens"] = max_tokens
        body["temperature"] = 0
    return {"custom_id": spec["id"], "method": "POST",
            "url": "/v1/chat/completions", "body": body}


def to_gemini(spec: dict, max_tokens: int) -> dict:
    # Model is set at batch-create time, not per line.
    # thinking_budget=0 disables Gemini's default extended thinking, so
    # the visible answer appears immediately (otherwise thinking eats the whole
    # max_output_tokens budget and the response comes back empty). This also
    # matches how the open-source models were run for the MCQ rounds (thinking off).
    parts = [{"text": spec["prompt"]}]
    for b64 in spec["images"]:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
    return {
        "key": spec["id"],
        "request": {
            "contents": [{"parts": parts}],
            "generation_config": {
                "temperature": 0,
                "max_output_tokens": max_tokens,
                "thinking_config": {"thinking_budget": 0},
            },
        },
    }


class ChunkWriter:
    """Rotates JSONL files every `chunk_size` lines: <stem>__000.jsonl, __001..."""

    def __init__(self, stem: Path, chunk_size: int):
        self.stem = stem
        self.chunk_size = chunk_size
        self.n = 0
        self.chunk = 0
        self.fh = None
        stem.parent.mkdir(parents=True, exist_ok=True)

    def _rotate(self):
        if self.fh:
            self.fh.close()
        path = self.stem.parent / f"{self.stem.name}__{self.chunk:03d}.jsonl"
        self.fh = open(path, "w")

    def write(self, obj: dict):
        if self.fh is None or self.n and self.n % self.chunk_size == 0:
            if self.n:
                self.chunk += 1
            self._rotate()
        self.fh.write(json.dumps(obj) + "\n")
        self.n += 1

    def close(self):
        if self.fh:
            self.fh.close()


# ── request generators (yield provider-agnostic specs) ──────────────────────────
def gen_knowledge(mode: str):
    """56 text requests (14 AUs x 4 rotations)."""
    n = 0
    for au in BENCHMARK_AUS:
        for rot in range(N_ROTATIONS):
            prompt, correct = knowledge_prompt(au, rot, mode)
            cid = f"kn{n}"
            n += 1
            yield {
                "id": cid, "prompt": prompt, "images": [],
                "label": {"id": cid, "round": "knowledge", "mode": mode, "au": au,
                          "rotation": rot, "kind": "letter", "correct": correct},
            }


def gen_grounding(resize: int, quality: int, limit: "int | None"):
    store = ImageStore()
    for regime in REGIME_NAMES:
        index = {s["sample_id"]: i for i, s in enumerate(load_benchmark(regime)["samples"])}
        for sample, au_options, correct, boxes in iter_grounding_items(str(benchmark_json(regime, "test"))):
            i = index[sample["sample_id"]]
            if limit and i >= limit:
                continue
            au = sample["au"]
            labeled = draw_labeled_boxes(store.target(sample), au_options, boxes)
            cid = f"gr_{regime}_{i}"
            yield {
                "id": cid,
                "prompt": GROUNDING_PROMPT.format(au_desc=AU_DESCRIPTIONS[au]),
                "images": [_encode(labeled, resize, quality)],
                "label": {"id": cid, "round": "grounding", "regime": regime,
                          "sample_id": sample["sample_id"], "au": au, "kind": "letter",
                          "au_options": dict(zip(GR_LABELS, au_options)), "correct": correct},
            }
    store.close()


def gen_detection(conditions: list, resize: int, quality: int, limit: "int | None"):
    store = ImageStore()
    for regime in REGIME_NAMES:
        samples = load_benchmark(regime)["samples"]
        samples = samples[:limit] if limit else samples
        mism = load_mismatched_references(regime) if "mismatched" in conditions else {}
        for i, s in enumerate(samples):
            au = s["au"]
            au_desc = AU_DESCRIPTIONS[au]
            tgt_b64 = _encode(store.target(s), resize, quality)
            for cond in conditions:
                if cond == "solo":
                    prompt = PROMPT_SOLO.format(au_desc=au_desc)
                    imgs = [tgt_b64]
                else:
                    key = (s["neutral_frame_key"] if cond == "reference"
                           else mism[s["sample_id"]]["neutral_frame_key"])
                    neu = store.read(s["neutral_lmdb_path"], key)
                    prompt = PROMPT_REFERENCE.format(au_desc=au_desc)
                    imgs = [_encode(neu, resize, quality), tgt_b64]   # neutral first
                cid = f"dt_{regime}_{cond}_{i}"
                yield {
                    "id": cid, "prompt": prompt, "images": imgs,
                    "label": {"id": cid, "round": "detection", "regime": regime,
                              "condition": cond, "sample_id": s["sample_id"], "au": au,
                              "kind": "yesno", "y_true": int(s["binary_label"])},
                }
    store.close()


# ── main ────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None,
                    help="output root (default: <results>/api). Use a separate directory "
                         "for every build: labels.jsonl is overwritten, and custom_ids are "
                         "not unique across --knowledge-mode values.")
    ap.add_argument("--rounds", nargs="+",
                    default=["knowledge", "grounding", "detection"],
                    choices=["knowledge", "grounding", "detection"])
    ap.add_argument("--providers", nargs="+", default=["openai", "gemini"],
                    choices=["openai", "gemini"])
    ap.add_argument("--conditions", nargs="+",
                    default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--knowledge-mode", default="description",
                    choices=["description", "muscle"])
    ap.add_argument("--resize", type=int, default=512, help="max image long edge px")
    ap.add_argument("--quality", type=int, default=90, help="JPEG quality")
    ap.add_argument("--chunk-size", type=int, default=1500, help="requests per batch file")
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N samples per regime (cheap test)")
    ap.add_argument("--openai-model", default="gpt-5.4-mini")
    # The paper's GPT-5.4-mini run used detail=high with 300 requests per batch file
    # (the Batch API's enqueued-token cap is checked against a worst-case estimate).
    ap.add_argument("--openai-detail", default="high", choices=["auto", "low", "high"])
    ap.add_argument("--openai-reasoning", default="auto",
                    choices=["auto", "on", "off"],
                    help="GPT-5 reasoning-model request shape; 'auto' = on for gpt-5* models")
    ap.add_argument("--max-tokens", type=int, default=16,
                    help="output cap; only needs to fit a letter/yes-no. Raise if a "
                         "verbose model gets truncated before its answer.")
    args = ap.parse_args()

    OUT_DIR = Path(args.out_dir) if args.out_dir is not None else results_dir() / "api"
    BATCH_DIR = OUT_DIR / "batches"

    writers = {p: {} for p in args.providers}   # provider -> round -> ChunkWriter
    def writer(provider, rnd):
        if rnd not in writers[provider]:
            stem = BATCH_DIR / provider / rnd
            writers[provider][rnd] = ChunkWriter(stem, args.chunk_size)
        return writers[provider][rnd]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels_fh = open(OUT_DIR / "labels.jsonl", "w")

    generators = []
    if "knowledge" in args.rounds:
        generators.append(("knowledge", gen_knowledge(args.knowledge_mode)))
    if "grounding" in args.rounds:
        generators.append(("grounding", gen_grounding(args.resize, args.quality, args.limit)))
    if "detection" in args.rounds:
        generators.append(("detection",
                           gen_detection(args.conditions, args.resize, args.quality, args.limit)))

    counts = {}
    for rnd, gen in generators:
        n = 0
        for spec in gen:
            labels_fh.write(json.dumps(spec["label"]) + "\n")
            for p in args.providers:
                if p == "openai":
                    reasoning = (args.openai_reasoning == "on" or
                                 (args.openai_reasoning == "auto" and
                                  args.openai_model.lower().startswith("gpt-5")))
                    line = to_openai(spec, args.openai_model, args.openai_detail,
                                     args.max_tokens, reasoning)
                else:
                    line = to_gemini(spec, args.max_tokens)
                writer(p, rnd).write(line)
            n += 1
            if n % 2000 == 0:
                print(f"  [{rnd}] {n} requests ...")
        counts[rnd] = n
        print(f"[{rnd}] {n} requests")

    labels_fh.close()
    for p in writers:
        for w in writers[p].values():
            w.close()

    print("\nDone. Wrote:")
    for p in args.providers:
        files = sorted((BATCH_DIR / p).glob("*.jsonl"))
        print(f"  {p:8s}: {len(files)} batch file(s) under {BATCH_DIR / p}")
    print(f"  labels  : {OUT_DIR / 'labels.jsonl'}  ({sum(counts.values())} requests/provider)")
    print("\nNext: scripts/api/run_openai_batch.py, run_gemini_batch.py or run_gemini_sync.py")


if __name__ == "__main__":
    main()
