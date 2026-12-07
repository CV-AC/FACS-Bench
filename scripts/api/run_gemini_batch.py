"""
run_gemini_batch.py — submit / poll / download Google Gemini Batch jobs.

Gemini batch mode = 50% cheaper than sync. Each batch input file (from
build_requests.py, in {"key","request"} JSONL form) is uploaded via the Files
API and turned into a batch job. Results download to results/api/outputs/gemini/.

Set your key first:
    export GEMINI_API_KEY=...        # or GOOGLE_API_KEY

Usage:
    python scripts/api/run_gemini_batch.py submit
    python scripts/api/run_gemini_batch.py poll
    python scripts/api/run_gemini_batch.py run

NOTE: Google's batch surface in `google-genai` still moves. This targets the
current `client.batches.create(model=..., src=<uploaded file name>)` shape; if
your installed SDK differs, the three calls to adjust are marked `# SDK:` below.
Verify with:  python -c "import google.genai, inspect; print(inspect.signature(google.genai.Client().batches.create))"
"""

import argparse
import json
import time
from pathlib import Path

from google import genai

MODEL     = "gemini-3.5-flash"   # override with --model
BATCH_DIR = Path("results/api/batches/gemini")
OUT_DIR   = Path("results/api/outputs/gemini")
STATE     = Path("results/api/state_gemini.json")

DONE_STATES = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED",
               "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(st: dict):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=2))


def _wait_active(client, file_name: str, timeout: int = 180):
    """Uploaded files process asynchronously; a batch referencing a non-ACTIVE
    file fails with 400 FAILED_PRECONDITION. Poll until ACTIVE."""
    for _ in range(timeout // 2):
        fobj = client.files.get(name=file_name)
        state = getattr(fobj.state, "name", str(fobj.state))
        if state == "ACTIVE":
            return
        if state in ("FAILED", "STATE_UNSPECIFIED"):
            raise RuntimeError(f"file {file_name} processing state={state}")
        time.sleep(2)
    raise RuntimeError(f"file {file_name} not ACTIVE after {timeout}s")


def submit(client, model: str) -> int:
    """Submit any not-yet-submitted batch files. Returns the number still pending
    (e.g. because the batch-queue quota is full — retry later once jobs finish)."""
    st = load_state()
    files = sorted(BATCH_DIR.glob("*.jsonl"))
    if not files:
        print(f"No batch files in {BATCH_DIR}. Run build_requests.py first.")
        return 0
    for f in files:
        key = f.name
        if key in st and st[key].get("job_name"):
            continue
        try:
            # SDK: upload the JSONL as a File, wait until ACTIVE, then create the batch.
            up = client.files.upload(file=str(f),
                                     config={"mime_type": "application/jsonl"})
            _wait_active(client, up.name)
            job = client.batches.create(model=model, src=up.name)   # SDK: create
            st[key] = {"file_name": up.name, "job_name": job.name,
                       "state": getattr(job.state, "name", str(job.state))}
            print(f"[submit] {key} -> {job.name}")
            save_state(st)
        except Exception as e:
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                # Batch-queue quota is full; stop submitting this round and retry
                # later — running jobs will free the quota as they complete.
                print(f"[quota] {key}: batch queue full (429). Will retry after "
                      f"running jobs finish.")
                break
            raise
    remaining = sum(1 for f in files
                    if f.name not in st or not st[f.name].get("job_name"))
    return remaining


def _state_name(job) -> str:
    s = getattr(job, "state", None)
    return getattr(s, "name", str(s))


def poll(client) -> bool:
    st = load_state()
    if not st:
        print("No submitted jobs. Run `submit` first.")
        return True
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_done = True
    for key, info in st.items():
        if info.get("downloaded"):
            continue
        job = client.batches.get(name=info["job_name"])   # SDK: get
        state = _state_name(job)
        info["state"] = state
        print(f"{key:32s} {state}")
        if state == "JOB_STATE_SUCCEEDED":
            dest = getattr(job, "dest", None)
            out_name = getattr(dest, "file_name", None) if dest else None
            if out_name:
                content = client.files.download(file=out_name)   # SDK: download
                text = content.decode() if isinstance(content, (bytes, bytearray)) else content
                (OUT_DIR / f"{key}.out.jsonl").write_text(text)
                print(f"    -> downloaded {key}.out.jsonl")
            else:
                # Some SDK versions inline results on job.dest.inlined_responses
                inl = getattr(getattr(job, "dest", None), "inlined_responses", None)
                if inl:
                    with open(OUT_DIR / f"{key}.out.jsonl", "w") as fh:
                        for r in inl:
                            fh.write(json.dumps(r, default=str) + "\n")
                    print(f"    -> wrote inlined {key}.out.jsonl")
            info["downloaded"] = True
        elif state in DONE_STATES:
            info["downloaded"] = True
            print(f"    !! {key} ended as {state}")
        else:
            all_done = False
        save_state(st)
    return all_done


def main():
    global BATCH_DIR, OUT_DIR, STATE
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "poll", "run"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--interval", type=int, default=120)
    ap.add_argument("--api-dir", default=None,
                    help="override the api root (default: results/api). Must match "
                         "the --out-dir used with build_requests.py for this batch.")
    args = ap.parse_args()
    if args.api_dir is not None:
        root = Path(args.api_dir)
        BATCH_DIR = root / "batches" / "gemini"
        OUT_DIR = root / "outputs" / "gemini"
        STATE = root / "state_gemini.json"
    client = genai.Client()   # reads GEMINI_API_KEY / GOOGLE_API_KEY

    if args.cmd == "submit":
        submit(client, args.model)
    elif args.cmd == "poll":
        poll(client)
    else:
        while True:
            pending = submit(client, args.model)   # retries queue-full files as quota frees
            done = poll(client)
            if pending == 0 and done:
                break
            if pending:
                print(f"... {pending} file(s) still pending submit (quota); "
                      f"waiting {args.interval}s\n")
            else:
                print(f"... waiting {args.interval}s\n")
            time.sleep(args.interval)
        print("\nAll Gemini batches done. Score with scripts/api/score.py")


if __name__ == "__main__":
    main()
