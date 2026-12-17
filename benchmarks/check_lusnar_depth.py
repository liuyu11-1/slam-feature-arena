"""Reproduce the per-sequence depth convention check with real stereo images."""
from pathlib import Path
import argparse
import csv
import sys

import cv2
import numpy as np

from lusnar_geometry import C, F, BASELINE, SIDE, load_pair


def validate(root: Path, sequence: int, frame: int) -> list[float]:
    pair = load_pair(root, sequence, frame, size=None)
    y, x = np.mgrid[0:SIDE:3, 0:SIDE:3].astype(np.float32)
    z = pair.depth1[::3, ::3]
    rho = np.sqrt(1 + ((x - C) / F) ** 2 + ((y - C) / F) ** 2)
    # Undo range correction to evaluate both hypotheses on the raw PFM values.
    raw = z * rho if sequence == 9 else z
    candidates = (raw, raw / rho)
    masks = [(d < 20) & (x >= F * BASELINE / d) for d in candidates]
    common = masks[0] & masks[1]
    scores = []
    for d in candidates:
        right = cv2.remap(pair.gray2, x - F * BASELINE / d, y, cv2.INTER_LINEAR)
        delta = cv2.absdiff(right, pair.gray1[::3, ::3])
        scores.append(float(delta[common].mean()))
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["sequence", "frame", "mae_if_z", "mae_if_range"])
    for seq in range(1, 10):
        for i in (120, 350, 750):
            scores = validate(args.root, seq, i)
            writer.writerow([seq, i, *[round(x, 3) for x in scores]])
