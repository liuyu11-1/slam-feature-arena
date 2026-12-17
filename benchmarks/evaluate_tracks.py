"""Track one set of LuSNAR detections over five adjacent LK steps without replenishment.

Run from the project root with python -m benchmarks.evaluate_tracks ROOT OUTPUT.
All depth-based scoring happens after tracking. Each step is tested from the
previous tracked location, so the score does not measure cumulative drift.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from benchmarks.evaluate import FRAMES, coverage, detect, match
from benchmarks.lusnar_geometry import load_pair
from src.core.base import FeatureResult


DETECTORS = ("SuperPoint", "ALIKED", "ORB", "GFTT (Shi-Tomasi)", "XFeat", "XFeat (Grid)")
STEPS = 5
TOLERANCE = 3.0


def track(images, initial, mode="LK"):
    """Only the project's forward/backward LK test prunes tracks."""
    features = initial
    ids = np.arange(len(features.keypoints))
    history = []
    for first, second in zip(images, images[1:]):
        matches, _ = match(features, None, first, second, mode)
        ids = ids[matches.matches[:, 0]]
        history.append((ids, matches.matched_kpts1, matches.matched_kpts2))
        features = FeatureResult(keypoints=matches.matched_kpts2, image_size=initial.image_size)
    return history


def score(pairs, xy0, history):
    """For each prefix, require every depth projection to be valid and within 3 px."""
    scorable = np.ones(len(xy0), dtype=bool)
    correct = scorable.copy()
    for step, (pair, (ids, src, dst)) in enumerate(zip(pairs, history), start=1):
        errors = pair.errors(src, dst)
        scorable[ids] &= np.isfinite(errors)
        correct[ids] &= np.isfinite(errors) & (errors <= TOLERANCE)
        kept = correct[ids]
        start_cells, _ = coverage(xy0[ids[kept]], len(pair.gray1))
        end_cells, _ = coverage(dst[kept], len(pair.gray2))
        yield dict(step=step, time1=pairs[0].timestamp1, time2=pair.timestamp2,
                   extracted=len(xy0), survivors=len(ids), scored=int(scorable[ids].sum()),
                   correct=int(kept.sum()), correct_start_cells=start_cells,
                   correct_end_cells=end_cells)


def summarize(rows, detectors=DETECTORS):
    for step in range(1, STEPS + 1):
        for name in detectors:
            group = [r for r in rows if r["detector"] == name and r["step"] == step]
            counts = {k: sum(r[k] for r in group) for k in (
                "extracted", "survivors", "scored", "correct", "correct_start_cells", "correct_end_cells"
            )}
            means = {f"mean_{k}": round(v / len(group), 3) for k, v in counts.items()}
            yield dict(detector=name, step=step, windows=len(group), **means,
                       correct_per_initial=round(counts["correct"] / counts["extracted"], 5)
                       if counts["extracted"] else "",
                       correct_per_scored=round(counts["correct"] / counts["scored"], 5)
                       if counts["scored"] else "")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(size=args.size, budget=args.budget, sequences=args.sequences, frames=args.frames,
                  steps=STEPS, tolerance_px=TOLERANCE, detectors=args.detectors, exposure=args.exposure,
                  device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                  torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__)
    (args.output / "tracks_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(config, flush=True)
    rows = []
    for sequence in args.sequences:
        for frame in args.frames:
            pairs = [load_pair(args.root, sequence, i, i + 1, size=args.size)
                     for i in range(frame, frame + STEPS)]
            images = [cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                      for gray in [pairs[0].gray1, *(p.gray2 for p in pairs)]]
            for name in args.detectors:
                first, _ = detect(images[0], name, args.budget)
                history = track(images, first, "LKExposure" if args.exposure else "LK")
                for stats in score(pairs, first.keypoints, history):
                    rows.append(dict(sequence=sequence, frame=frame, detector=name, **stats))
            print(f"Moon_{sequence} {frame} complete", flush=True)
    write_csv(args.output / "tracks.csv", rows)
    write_csv(args.output / "tracks_summary.csv", list(summarize(rows, args.detectors)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", nargs="+", type=int, default=list(FRAMES))
    parser.add_argument("--sequences", nargs="+", type=int, default=list(range(1, 10)))
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--budget", type=int, default=500)
    parser.add_argument("--exposure", action="store_true", help="Attempt to recover failed tracks on brightness changes")
    parser.add_argument("--detectors", nargs="+", choices=(*DETECTORS, "SuperPoint (Grid)", "SuperPoint (Adaptive)"), default=DETECTORS)
    run(parser.parse_args())
