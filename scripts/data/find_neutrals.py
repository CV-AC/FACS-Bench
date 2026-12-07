"""Select — or verify — each subject's neutral reference frame.

    # check the released references against the raw annotations
    python scripts/data/find_neutrals.py --verify

    # run the selection again
    python scripts/data/find_neutrals.py --out /tmp/fb/neutral_frames.json

The reference of a subject is a frame with the lowest summed intensity over the
dataset's AUs. Many frames tie at the minimum; the selection breaks ties by first
occurrence, whereas the released file was produced with a CPU-dependent tie order.
A re-run therefore returns equally neutral but mostly different frames, and
`--verify` is the meaningful check. Requires the source datasets (README).
"""

import argparse
import sys

from facs_bench.data.neutral_finder import NeutralFinder
from facs_bench.paths import NEUTRAL_FRAMES_JSON

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="write a fresh selection to this file")
    ap.add_argument("--verify", action="store_true",
                    help="check that the released references attain the minimal intensity sum")
    ap.add_argument("--reference", default=str(NEUTRAL_FRAMES_JSON))
    args = ap.parse_args()
    if args.verify:
        sys.exit(0 if NeutralFinder().verify(args.reference) else 1)
    if not args.out:
        ap.error("give --out or --verify")
    NeutralFinder(top_k=5).find_all(output_json=args.out)
