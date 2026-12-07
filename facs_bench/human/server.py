"""Local annotation server for the FACS-Bench human study.

Each annotator answers all 224 trials (data/human_study/trials.json) in a personal
random order. A trial shows the AU definition; pressing "Show images" reveals the
neutral reference and the target and starts the timer; the yes/no click stores the
answer and the elapsed time. Ground truth is never loaded by the server.

    python -m facs_bench.human.server                       # http://<host>:5050
    python -m facs_bench.human.server --export annotator1   # → <results>/human_study/annotator1.jsonl

Do NOT expose this server publicly: DISFA / BP4D / BP4D+ are restricted-access
datasets. Run it on a local network / through an SSH tunnel only.
"""

import argparse
import io
import json
import random
import secrets
import sqlite3
from pathlib import Path

from flask import Flask, abort, redirect, render_template, request, send_file, session, url_for

from facs_bench.constants import AU_DESCRIPTIONS
from facs_bench.data.benchmark import ImageStore
from facs_bench.human.study import load_trials
from facs_bench.paths import results_dir

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

DB_PATH = results_dir() / "human_study" / "annotations.db"
_store = ImageStore()
_trials: "dict | None" = None


def trials() -> dict:
    global _trials
    if _trials is None:
        _trials = {t["trial_id"]: t for t in load_trials()}
    return _trials


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS annotations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            annotator_id TEXT NOT NULL,
            trial_id TEXT NOT NULL,
            response INTEGER NOT NULL,
            elapsed_ms INTEGER NOT NULL,
            submitted_at TEXT NOT NULL DEFAULT (datetime('now')),
            UNIQUE(annotator_id, trial_id)
        )
    """)
    conn.commit()
    return conn


def answered(conn, annotator_id: str) -> set[str]:
    rows = conn.execute("SELECT trial_id FROM annotations WHERE annotator_id = ?", (annotator_id,))
    return {r["trial_id"] for r in rows.fetchall()}


def personal_order(annotator_id: str) -> list[str]:
    order = list(trials())
    random.Random(annotator_id).shuffle(order)
    return order


@app.route("/")
def index():
    return render_template("login.html")


@app.route("/login", methods=["POST"])
def login():
    annotator_id = request.form.get("annotator_id", "").strip()
    if not annotator_id:
        return redirect(url_for("index"))
    session["annotator_id"] = annotator_id
    return redirect(url_for("annotate"))


@app.route("/logout")
def logout():
    session.pop("annotator_id", None)
    return redirect(url_for("index"))


@app.route("/annotate")
def annotate():
    annotator_id = session.get("annotator_id")
    if not annotator_id:
        return redirect(url_for("index"))
    order = personal_order(annotator_id)
    done = answered(get_conn(), annotator_id)
    remaining = [t for t in order if t not in done]
    if not remaining:
        return render_template("done.html", annotator_id=annotator_id, total=len(order))
    trial_id = remaining[0]
    return render_template(
        "annotate.html",
        annotator_id=annotator_id,
        trial_id=trial_id,
        au_desc=AU_DESCRIPTIONS[trials()[trial_id]["au"]],
        progress_done=len(order) - len(remaining),
        progress_total=len(order),
    )


@app.route("/image/<trial_id>/<which>")
def image(trial_id, which):
    trial = trials().get(trial_id)
    if trial is None or which not in ("target", "neutral"):
        abort(404)
    img = _store.target(trial) if which == "target" else _store.neutral(trial)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return send_file(buf, mimetype="image/jpeg")


@app.route("/submit", methods=["POST"])
def submit():
    annotator_id = session.get("annotator_id")
    if not annotator_id:
        return redirect(url_for("index"))
    conn = get_conn()
    conn.execute(
        """INSERT INTO annotations (annotator_id, trial_id, response, elapsed_ms)
           VALUES (?, ?, ?, ?)
           ON CONFLICT(annotator_id, trial_id) DO UPDATE SET
             response=excluded.response, elapsed_ms=excluded.elapsed_ms,
             submitted_at=datetime('now')""",
        (annotator_id, request.form["trial_id"], int(request.form["response"]),
         int(request.form.get("elapsed_ms", 0))),
    )
    conn.commit()
    return redirect(url_for("annotate"))


def export(annotator_id: str) -> Path:
    """Write one annotator's answers in the format scripts/human_study/score.py reads."""
    rows = get_conn().execute(
        "SELECT trial_id, response, elapsed_ms FROM annotations WHERE annotator_id = ?",
        (annotator_id,)).fetchall()
    out = DB_PATH.parent / f"{annotator_id}.jsonl"
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps({"trial_id": r["trial_id"], "response": r["response"],
                                "elapsed_ms": r["elapsed_ms"]}) + "\n")
    print(f"{len(rows)} answers → {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", metavar="ANNOTATOR_ID", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5050)
    args = ap.parse_args()
    if args.export:
        export(args.export)
    else:
        app.run(host=args.host, port=args.port, debug=False)
