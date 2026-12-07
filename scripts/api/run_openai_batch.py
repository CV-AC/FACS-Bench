"""
run_openai_batch.py — submit / poll / download OpenAI Batch API jobs.

Batch API = 50% cheaper than sync, up to 24h turnaround. Each batch input file
(from build_requests.py) is uploaded, turned into a batch, then polled. Results
are downloaded to results/api/outputs/openai/.

Set your key first:
    export OPENAI_API_KEY=sk-...

Usage:
    # submit every openai batch file that isn't submitted yet
    python scripts/api/run_openai_batch.py submit

    # poll running batches and download any that finished
    python scripts/api/run_openai_batch.py poll

    # submit + poll-until-done in one go
    python scripts/api/run_openai_batch.py run
"""

import argparse
import json
import time
from pathlib import Path

from openai import OpenAI

BATCH_DIR = Path("results/api/batches/openai")
OUT_DIR   = Path("results/api/outputs/openai")
STATE     = Path("results/api/state_openai.json")


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(st: dict):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=2))


# gpt-5.4-mini's Batch API reserves a large FIXED ~2850 enqueued tokens per request
# (independent of detail / max_completion_tokens), so the org's 2M cap allows only
# ~700 in-flight requests. With ~350-request batch files that is 2 batches at a time.
MAX_INFLIGHT = 2


def submit(client: OpenAI) -> int:
    """Submit not-yet-submitted files. Returns count still pending (e.g. the
    enqueued-token limit is full — retry later as running batches finish)."""
    st = load_state()
    files = sorted(BATCH_DIR.glob("*.jsonl"))
    if not files:
        print(f"No batch files in {BATCH_DIR}. Run build_requests.py first.")
        return 0
    inflight = sum(1 for k, v in st.items()
                   if v.get("batch_id") and not v.get("downloaded"))
    for f in files:
        key = f.name
        if key in st and st[key].get("batch_id"):
            continue
        if inflight >= MAX_INFLIGHT:
            print(f"[throttle] {inflight} batches in flight (cap {MAX_INFLIGHT}); "
                  f"holding the rest until some finish.")
            break
        try:
            up = client.files.create(file=open(f, "rb"), purpose="batch")
            batch = client.batches.create(
                input_file_id=up.id,
                endpoint="/v1/chat/completions",
                completion_window="24h",
            )
            st[key] = {"input_file_id": up.id, "batch_id": batch.id, "status": batch.status}
            inflight += 1
            print(f"[submit] {key} -> {batch.id}")
            save_state(st)
        except Exception as e:
            msg = str(e).lower()
            if "token" in msg and "limit" in msg or "429" in msg or "rate limit" in msg:
                print(f"[quota] {key}: enqueued-token/rate limit hit. Will retry "
                      f"after running batches finish.")
                break
            raise
    return sum(1 for f in files
               if f.name not in st or not st[f.name].get("batch_id"))


def poll(client: OpenAI) -> bool:
    st = load_state()
    if not st:
        print("No submitted batches. Run `submit` first.")
        return True
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_done = True
    retry_keys = []   # token-limit failures: clear state so `submit` resubmits them
    for key, info in st.items():
        if info.get("downloaded"):
            continue
        batch = client.batches.retrieve(info["batch_id"])
        info["status"] = batch.status
        print(f"{key:32s} {batch.status:12s} "
              f"({batch.request_counts.completed}/{batch.request_counts.total})")
        if batch.status == "completed" and batch.output_file_id:
            content = client.files.content(batch.output_file_id).text
            (OUT_DIR / f"{key}.out.jsonl").write_text(content)
            if batch.error_file_id:
                err = client.files.content(batch.error_file_id).text
                (OUT_DIR / f"{key}.err.jsonl").write_text(err)
            info["downloaded"] = True
            print(f"    -> downloaded {key}.out.jsonl")
        elif batch.status in ("failed", "expired", "cancelled"):
            # Distinguish transient enqueued-token-limit failures (batch was created
            # but rejected because the org's 2M enqueued-token cap was full) from
            # genuine failures. The former should be resubmitted once running batches
            # finish and free quota, not abandoned.
            errs = getattr(batch, "errors", None)
            msg = ""
            if errs is not None:
                data = getattr(errs, "data", None) or []
                msg = " ".join((getattr(e, "code", "") or "") + " " +
                               (getattr(e, "message", "") or "") for e in data).lower()
            if batch.status == "failed" and ("token_limit" in msg or
                                             ("enqueued" in msg and "limit" in msg)):
                retry_keys.append(key)
                all_done = False
                print(f"    ~~ {key} hit enqueued-token limit; will resubmit when quota frees")
            else:
                info["downloaded"] = True   # nothing to fetch; stop polling it
                print(f"    !! {key} ended as {batch.status}")
        else:
            all_done = False
        save_state(st)
    for key in retry_keys:
        st.pop(key, None)   # forget it entirely -> submit() treats it as not-yet-submitted
    if retry_keys:
        save_state(st)
    return all_done


def main():
    global BATCH_DIR, OUT_DIR, STATE
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "poll", "run"])
    ap.add_argument("--interval", type=int, default=120, help="poll seconds (run mode)")
    ap.add_argument("--api-dir", default=None,
                    help="override the api root (default: results/api). Must match "
                         "the --out-dir used with build_requests.py for this batch.")
    args = ap.parse_args()
    if args.api_dir is not None:
        root = Path(args.api_dir)
        BATCH_DIR = root / "batches" / "openai"
        OUT_DIR = root / "outputs" / "openai"
        STATE = root / "state_openai.json"
    client = OpenAI()   # reads OPENAI_API_KEY

    if args.cmd == "submit":
        submit(client)
    elif args.cmd == "poll":
        poll(client)
    else:
        while True:
            pending = submit(client)          # retries limit-blocked files as quota frees
            done = poll(client)
            if pending == 0 and done:
                break
            print(f"... {pending} pending submit, waiting {args.interval}s\n"
                  if pending else f"... waiting {args.interval}s\n")
            time.sleep(args.interval)
        print("\nAll OpenAI batches done. Score with scripts/api/score.py")


if __name__ == "__main__":
    main()
