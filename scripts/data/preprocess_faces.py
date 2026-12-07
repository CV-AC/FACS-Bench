"""Turn raw dataset frames into the aligned 224 x 224 face crops FACS-Bench uses.

RetinaFace detects the face and its five landmarks in every frame; a similarity
transform maps them onto a fixed template (facs_bench/data/face_align.py) and the
aligned crop is saved as JPEG.

    pip install retinaface-pytorch

    # DISFA: frames extracted as <subject>/frame_00001.jpg (1-indexed)
    #        → <subject>/0.jpg, the frame key of the benchmark
    python scripts/data/preprocess_faces.py --input-dir /raw/disfa_frames --output-dir /crops/disfa \\
        --numeric-names --index-offset -1

    # BP4D / BP4D+: frames stored as <subject>/<task>/<frame_no>.jpg (leading zeros are dropped)
    python scripts/data/preprocess_faces.py --input-dir /raw/bp4d --output-dir /crops/bp4d --numeric-names

    # then pack the crops into the LMDB the code reads
    python scripts/data/build_lmdb.py --frames-dir /crops/disfa --dataset disfa --only-benchmark

Output files mirror the directory structure of the input. With `--numeric-names`
a file is named by the integer in its stem plus `--index-offset`, which yields the
benchmark's frame keys (DISFA "<subject>/<0-indexed frame>.jpg", BP4D / BP4D+
"<subject>/<task>/<frame_no>.jpg"). `--only-benchmark DATASET` restricts the work to
the frames the benchmark references.

If no face is detected in a frame, the transform of the previous frame of the same
directory is reused (frames are consecutive video frames); such frames are listed
in <output-dir>/no_detection.txt.
"""

import argparse
import re
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from facs_bench.data.face_align import CROP_SIZE, RetinaFaceDetector, align_face

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def output_name(path: Path, numeric: bool, offset: int) -> str:
    if not numeric:
        return path.stem + ".jpg"
    digits = re.findall(r"\d+", path.stem)
    if not digits:
        raise ValueError(f"--numeric-names: no number in file name {path.name}")
    return f"{int(digits[-1]) + offset}.jpg"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--numeric-names", action="store_true",
                    help="name outputs by the integer in the file stem (+ --index-offset)")
    ap.add_argument("--index-offset", type=int, default=0)
    ap.add_argument("--only-benchmark", default=None, choices=["disfa", "bp4d", "bp4dplus"],
                    help="process only frames referenced by the benchmark manifests of this dataset")
    ap.add_argument("--size", type=int, default=CROP_SIZE)
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality of the crops")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-size", type=int, default=1024, help="longer image side fed to the detector")
    args = ap.parse_args()

    src, dst = Path(args.input_dir), Path(args.output_dir)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGE_EXT)
    jobs = [(p, (p.parent.relative_to(src) / output_name(p, args.numeric_names, args.index_offset)).as_posix())
            for p in files]
    if args.only_benchmark:
        import json
        from facs_bench.constants import REGIME_NAMES, SPLITS
        from facs_bench.paths import benchmark_json
        wanted = set()
        for regime in REGIME_NAMES:
            for split in SPLITS:
                for s in json.load(open(benchmark_json(regime, split)))["samples"]:
                    if s["dataset"] == args.only_benchmark:
                        wanted.update((s["frame_key"], s["neutral_frame_key"]))
        missing = wanted - {key for _, key in jobs}
        jobs = [(p, key) for p, key in jobs if key in wanted]
        print(f"{len(jobs)} benchmark frames found" + (f", {len(missing)} missing (e.g. "
              f"{sorted(missing)[:3]})" if missing else ""))

    detector = RetinaFaceDetector(device=args.device, max_size=args.max_size)
    failed, last_dir, last_lm = [], None, None
    for path, key in tqdm(jobs, desc="aligning"):
        out = dst / key
        if out.exists():
            continue
        img = Image.open(path).convert("RGB")
        lm = detector.detect(img)
        if lm is None:
            failed.append(key)
            if last_lm is None or last_dir != path.parent:
                continue                                   # nothing to fall back on
            lm = last_lm
        last_dir, last_lm = path.parent, lm
        out.parent.mkdir(parents=True, exist_ok=True)
        align_face(img, lm, args.size).save(out, format="JPEG", quality=args.quality)

    if failed:
        (dst / "no_detection.txt").write_text("\n".join(failed) + "\n")
    print(f"done: {len(jobs) - len(failed)} detected, {len(failed)} without detection → {dst}")
