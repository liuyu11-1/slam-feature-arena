"""Score board outputs against a pair from the original local LuSNAR ZIP files."""
import argparse

import numpy as np

from .evaluate import coverage
from .lusnar_geometry import load_pair


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("npz")
    p.add_argument("--sequence", type=int, default=1)
    p.add_argument("--frame", type=int, default=120)
    p.add_argument("--gap", type=int, default=0, help="0 for stereo, 1 for next left frame")
    args = p.parse_args()
    with np.load(args.npz, allow_pickle=False) as blob:
        w, h = map(int, blob["size"])
        if w != h or w < 32 or w > 4096:
            p.error("Use the same square input as the LuSNAR benchmark")
        a, b, xy = blob["matched0"], blob["matched1"], blob["xy0"]
    other = args.frame + args.gap if args.gap else None
    pair = load_pair(args.root, args.sequence, args.frame, other, size=w)
    e = pair.errors(a, b)
    print(dict(points=len(xy), cells=coverage(xy, w)[0], raw=len(e),
               scored=int(np.isfinite(e).sum()), correct=int((e <= 3).sum()),
               correct_cells=coverage(a[e <= 3], w)[0]))


if __name__ == "__main__":
    main()
