"""Run a VLM on the 224-trial human-study subset, timing every call.

Same matched-Reference question the annotators see (neutral reference first, then
the target; AU definition given; yes/no).

    python scripts/human_study/run_vlm.py --backend hf     --model qwen3.6-27b
    python scripts/human_study/run_vlm.py --backend gemini --model gemini-3.5-flash   # GEMINI_API_KEY
    python scripts/human_study/run_vlm.py --backend openai --model gpt-5.4-mini       # OPENAI_API_KEY

Output: <results>/human_study/<model>.jsonl  ({trial_id, raw_text, elapsed_ms} per line).
Calls are sequential so that `elapsed_ms` is a per-item latency. Resumable.
"""

import argparse
import base64
import io
import json
import time

from facs_bench.constants import AU_DESCRIPTIONS
from facs_bench.data.benchmark import ImageStore
from facs_bench.human.study import load_trials
from facs_bench.paths import results_dir
from facs_bench.tasks.detection import PROMPT_REFERENCE, build_messages


def _jpeg(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def make_hf(model: str):
    from facs_bench.tasks.detection import DetectionEvaluator
    ev = DetectionEvaluator(model, max_new_tokens=16)
    return lambda au, neutral, target: ev._respond(au, True, target, neutral)


def make_gemini(model: str):
    from google import genai
    from google.genai import types
    client = genai.Client()
    cfg = types.GenerateContentConfig(
        temperature=0, max_output_tokens=16,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )

    def call(au, neutral, target):
        contents = [
            PROMPT_REFERENCE.format(au_desc=AU_DESCRIPTIONS[au]),
            types.Part.from_bytes(data=_jpeg(neutral), mime_type="image/jpeg"),
            types.Part.from_bytes(data=_jpeg(target), mime_type="image/jpeg"),
        ]
        return (client.models.generate_content(model=model, contents=contents, config=cfg).text or "").strip()
    return call


def make_openai(model: str, detail: str = "high"):
    from openai import OpenAI
    client = OpenAI()

    def call(au, neutral, target):
        content = [{"type": "text", "text": PROMPT_REFERENCE.format(au_desc=AU_DESCRIPTIONS[au])}]
        for img in (neutral, target):
            b64 = base64.b64encode(_jpeg(img)).decode("ascii")
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": detail}})
        r = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": content}],
            max_completion_tokens=64, reasoning_effort="none",
        )
        return r.choices[0].message.content or ""
    return call


def with_retries(call, retries: int = 5):
    def wrapped(*args):
        for attempt in range(retries):
            try:
                return call(*args)
            except Exception as e:                       # rate limits / transient server errors
                if attempt == retries - 1:
                    print(f"  [fail] {type(e).__name__}: {str(e)[:120]}")
                    return ""
                time.sleep(min(2 ** attempt, 30))
        return ""
    return wrapped


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=["hf", "gemini", "openai"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()

    out = results_dir(args.results_dir) / "human_study" / f"{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["trial_id"] for l in open(out)} if out.exists() else set()
    trials = [t for t in load_trials() if t["trial_id"] not in done]
    print(f"{len(done)} trials already done, {len(trials)} to go")

    call = {"hf": make_hf, "gemini": make_gemini, "openai": make_openai}[args.backend](args.model)
    if args.backend != "hf":
        call = with_retries(call)
    store = ImageStore()
    with open(out, "a") as f:
        for i, t in enumerate(trials, 1):
            neutral, target = store.neutral(t), store.target(t)
            t0 = time.time()
            text = call(t["au"], neutral, target)
            f.write(json.dumps({"trial_id": t["trial_id"], "raw_text": text,
                                "elapsed_ms": int((time.time() - t0) * 1000)}) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(trials)}")
    store.close()
    print(f"done → {out}")
