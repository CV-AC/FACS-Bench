"""Compute the AU region boxes of every benchmark frame with MediaPipe Face Landmarker.

    # regenerate the boxes of the test-split target frames and compare with the release
    python scripts/data/precompute_landmark_boxes.py --model face_landmarker.task \\
        --out /tmp/landmark_boxes.json --check

    # boxes for all target + neutral frames of all splits
    python scripts/data/precompute_landmark_boxes.py --model face_landmarker.task \\
        --splits train test --with-neutral --out /tmp/landmark_boxes_all.json

    # an external benchmark-style file (samples carrying their own `lmdb_path`)
    python scripts/data/precompute_landmark_boxes.py --model face_landmarker.task \\
        --json my_set.json --out my_set_boxes.json

Requirements: `pip install mediapipe` (needs libGLESv2 on Linux) and the model file
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
  (sha256 of the file used for the release:
   64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff).

The released data/benchmark/landmark_boxes.json is the reference for the
Grounding diagnosis. A recomputation does not return identical coordinates
(CPU delegate vs. the release: mean |Δ| 0.0007, max 0.018 of the image size, same
failed frame), so regenerate boxes only for new data.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from facs_bench.constants import REGIME_NAMES
from facs_bench.data.benchmark import (
    ImageStore, frame_id, load_benchmark, load_benchmark_file, load_landmark_boxes,
)
from facs_bench.landmarks import AU_LANDMARKS, AU_PADDING, landmark_bbox


def collect_frames(args) -> dict:
    """{frame id: (lmdb_path, frame_key)}"""
    datas = ([load_benchmark_file(args.json)] if args.json
             else [load_benchmark(r, s) for r in REGIME_NAMES for s in args.splits])
    frames: dict = {}
    for data in datas:
        for s in data["samples"]:
            frames.setdefault(frame_id(s), (s["lmdb_path"], s["frame_key"]))
            if args.with_neutral:
                frames.setdefault(frame_id(s, neutral=True),
                                  (s["neutral_lmdb_path"], s["neutral_frame_key"]))
    return frames


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to face_landmarker.task")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None, help="benchmark-style file (default: the benchmark)")
    ap.add_argument("--splits", nargs="+", default=["test"], choices=["train", "test"])
    ap.add_argument("--with-neutral", action="store_true", help="also process neutral frames")
    ap.add_argument("--gpu", action="store_true", help="use the MediaPipe GPU delegate")
    ap.add_argument("--check", action="store_true",
                    help="compare the result with the released landmark_boxes.json")
    args = ap.parse_args()

    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    frames = collect_frames(args)
    print(f"{len(frames)} unique frames")
    delegate = mp_tasks.BaseOptions.Delegate.GPU if args.gpu else mp_tasks.BaseOptions.Delegate.CPU
    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=args.model, delegate=delegate),
        num_faces=1,
    ))

    store = ImageStore()
    boxes, failed = {}, []
    for fid, (lmdb_path, key) in tqdm(frames.items(), desc="landmark detection"):
        img = store.read(lmdb_path, key)
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(img)))
        if not result.face_landmarks:
            failed.append(fid)        # no box is substituted; the frame is skipped by Grounding
            continue
        lms = result.face_landmarks[0]
        boxes[fid] = {au: bb for au in AU_LANDMARKS
                      if (bb := landmark_bbox(lms, AU_LANDMARKS[au], *AU_PADDING[au]))}
    store.close()

    print(f"{len(boxes)}/{len(frames)} frames succeeded; failed: {failed}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"meta": {"n_frames": len(boxes), "failed_keys": failed}, "boxes": boxes},
                  f, separators=(",", ":"))
    print(f"Saved → {args.out}")

    if args.check:
        ref, ref_failed = load_landmark_boxes()
        common = sorted(set(ref) & set(boxes))
        dev = [abs(a - b) for k in common for au in ref[k] if au in boxes[k]
               for a, b in zip(ref[k][au], boxes[k][au])]
        print(f"\ncheck vs release: {len(common)}/{len(ref)} released frames recomputed, "
              f"max |Δ| = {max(dev):.4f}, mean |Δ| = {np.mean(dev):.5f}, "
              f"failed sets equal: {set(failed) == ref_failed}")
