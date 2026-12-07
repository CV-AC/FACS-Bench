"""
run_gemini_sync.py — run the Gemini requests WITHOUT the Batch API.

Use this when Batch is unavailable (free-tier / no billing → batches.create
returns 400 FAILED_PRECONDITION). It reads the same {"key","request"} JSONL
files that build_requests.py produced and calls generate_content per line,
concurrently, writing outputs in the same envelope score.py expects. ~2x the
Batch price, but for this workload that's still only a few dollars.

Resumable: already-answered keys are skipped, so you can Ctrl-C and re-run.
Free tier has low RPM + daily caps — for the FULL run you'll want a paid key
(which also unlocks the cheaper Batch path).

Set your key first:
    export GEMINI_API_KEY=...

Usage:
    python scripts/api/run_gemini_sync.py                    # all gemini batch files
    python scripts/api/run_gemini_sync.py --workers 4 --model gemini-3.5-flash
"""

import argparse
import base64
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from google import genai
from google.genai import types

BATCH_DIR = Path("results/api/batches/gemini")
OUT_DIR   = Path("results/api/outputs/gemini")
OUT_FILE  = OUT_DIR / "sync.out.jsonl"

_write_lock = threading.Lock()


def build_contents(request: dict):
    parts = request["contents"][0]["parts"]
    contents = []
    for p in parts:
        if "text" in p:
            contents.append(p["text"])
        elif "inline_data" in p:
            d = p["inline_data"]
            contents.append(types.Part.from_bytes(
                data=base64.b64decode(d["data"]), mime_type=d["mime_type"]))
    return contents


def one(client, model, line, max_tokens, retries=5):
    req = json.loads(line)
    key = req["key"]
    contents = build_contents(req["request"])
    gcfg = req["request"].get("generation_config", {})
    cfg = types.GenerateContentConfig(
        temperature=0,
        max_output_tokens=gcfg.get("max_output_tokens", max_tokens),
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    text = ""
    for attempt in range(retries):
        try:
            r = client.models.generate_content(model=model, contents=contents, config=cfg)
            text = r.text or ""
            break
        except Exception as e:
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg or "500" in msg:
                time.sleep(min(2 ** attempt, 30))
                continue
            if attempt == retries - 1:
                print(f"  [fail] {key}: {type(e).__name__} {msg[:120]}")
            else:
                time.sleep(2 ** attempt)
    env = {"key": key, "response": {"candidates": [
        {"content": {"parts": [{"text": text}]}}]}}
    with _write_lock:
        with open(OUT_FILE, "a") as fh:
            fh.write(json.dumps(env) + "\n")
    return key, bool(text.strip())


def main():
    global BATCH_DIR, OUT_DIR, OUT_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.5-flash")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--api-dir", default=None,
                    help="override the api root (default: results/api). Must match "
                         "the --out-dir used with build_requests.py.")
    args = ap.parse_args()
    if args.api_dir is not None:
        root = Path(args.api_dir)
        BATCH_DIR = root / "batches" / "gemini"
        OUT_DIR = root / "outputs" / "gemini"
        OUT_FILE = OUT_DIR / "sync.out.jsonl"

    files = sorted(BATCH_DIR.glob("*.jsonl"))
    if not files:
        print(f"No batch files in {BATCH_DIR}. Run build_requests.py first.")
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    done = set()
    if OUT_FILE.exists():
        for line in open(OUT_FILE):
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    print(f"{len(done)} already done (will skip).")

    lines = []
    for f in files:
        for line in open(f):
            line = line.strip()
            if line and json.loads(line)["key"] not in done:
                lines.append(line)
    print(f"{len(lines)} requests to run with {args.workers} workers ...")

    client = genai.Client()
    n_ok = n_empty = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, client, args.model, ln, args.max_tokens) for ln in lines]
        for i, fu in enumerate(futs, 1):
            _, ok = fu.result()
            n_ok += ok
            n_empty += (not ok)
            if i % 50 == 0:
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(lines)}  ({rate:.1f}/s, {n_empty} empty so far)")

    print(f"\nDone. {n_ok} non-empty, {n_empty} empty -> {OUT_FILE}")
    print("Convert with:  python scripts/api/score.py --provider gemini --model <model key>")


if __name__ == "__main__":
    main()
