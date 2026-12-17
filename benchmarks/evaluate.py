"""Compare independently detected points and raw matches on LuSNAR ZIPs."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from src.core import REGISTRY
from .lusnar_geometry import load_pair

METHODS = {
    "GFTT (Shi-Tomasi)": ["LK"],
    "FAST": ["LK"],
    "ORB": ["Ratio", "MNN", "LK"],
    "AKAZE": ["Ratio", "MNN"],
    "BRISK": ["Ratio", "MNN"],
    "SIFT": ["Ratio", "MNN", "FLANN"],
    "SuperPoint": ["Ratio", "MNN", "LK", "LightGlue"],
    "SuperPoint (Grid)": ["Ratio", "MNN", "LK", "LightGlue"],
    "SuperPoint (Adaptive)": ["Ratio", "MNN", "LK", "LightGlue"],
    "ALIKED": ["Ratio", "MNN", "LK", "LightGlue"],
    "XFeat": ["Ratio", "MNN", "LK"],
    "XFeat (Grid)": ["Ratio", "MNN", "LK"],
}
MATCHERS = {"LK": "LK Optical Flow (KLT)", "LKExposure": "LK + Exposure", "MNN": "MNN + Ratio",
            "FLANN": "FLANN (KD-Tree / LSH)", "LightGlue": "LightGlue"}
FRAMES = (120, 350, 750, 520, 900, 1020)


def coverage(points, side):
    grid = np.clip(np.floor(points * 8 / side).astype(int), 0, 7)
    counts = np.bincount(grid[:, 0] + 8 * grid[:, 1], minlength=64)
    return int((counts > 0).sum()), int((counts >= 3).sum())


def redetect(projected, target, tolerance=3):
    """One-to-one recovery of visible sources by independent target detections."""
    valid = np.isfinite(projected).all(axis=1)
    if not valid.any() or not len(target):
        return int(valid.sum()), 0
    distances = cKDTree(projected[valid]).sparse_distance_matrix(
        cKDTree(target), tolerance, output_type="coo_matrix"
    )
    # Explicit zeros are edges too (exactly coincident locations).
    pairs = maximum_bipartite_matching(distances.tocsr(), perm_type="column")
    return int(valid.sum()), int((pairs >= 0).sum())


def timed(function, *args, **kwargs):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = function(*args, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return result, round(1000 * (time.perf_counter() - start), 4)


def detect(image, name, budget):
    opts = {"native_resolution": True} if name in ("SuperPoint", "SuperPoint (Grid)", "SuperPoint (Adaptive)", "ALIKED") else {}
    f, ms = timed(REGISTRY.get_extractor(name).extract, image, budget, **opts)
    if len(f.keypoints) > budget:
        raise ValueError(f"Unexpected keypoint budget overrun for {name}")
    return f, ms


def match(f, g, a, b, mode):
    norm = "Hamming" if f.descriptor_type == "binary" else "L2"
    method = MATCHERS.get(mode, f"BF-{norm} (Ratio Test)")
    return timed(REGISTRY.get_matcher(method).match, f, None if mode in ("LK", "LKExposure") else g, a, b)


def score(pair, name, inputs, modes, sample):
    a, b, (f, t1), (g, t2) = inputs
    xy = f.keypoints
    cells, dense = coverage(xy, len(a))
    visible, repeated = redetect(pair.project(xy), g.keypoints)
    near = depth_under(pair, xy) < 20
    feat = dict(detector=name, extracted=len(xy), target=len(g.keypoints), cells=cells,
                cells3=dense, near20=int(near.sum()), visible=visible, repeated=repeated,
                extract_ms=t1, target_ms=t2)
    if sample is not None:
        sample[name] = {"xy": np.round(xy.astype(float), 2).tolist(), "matches": {}}
    results = []
    for mode in modes:
        m, ms = match(f, g, a, b, mode)
        src, dst = m.matched_kpts1, m.matched_kpts2
        errors = pair.errors(src, dst)
        valid = np.isfinite(errors)
        good = errors <= 3
        spread, _ = coverage(src[good], len(a))
        t = t1 + ms + (0 if mode in ("LK", "LKExposure") else t2)
        results.append(dict(detector=name, matcher=mode, raw=len(src), scored=int(valid.sum()),
                            correct1=int((errors <= 1).sum()), correct=int(good.sum()),
                            correct_near20=int((good & (depth_under(pair, src) < 20)).sum()),
                            correct_cells=spread, median_px=round(float(np.median(errors[valid])), 4)
                            if valid.any() else "", match_ms=ms, pair_ms=round(t, 4)))
        if sample is not None:
            points = np.column_stack((src, dst, np.where(valid, good.astype(int), -1)))
            sample[name]["matches"][mode] = points.round(2).tolist()
    return feat, results


def depth_under(pair, xy):
    scale = len(pair.depth1) / len(pair.gray1)
    x, y = np.clip(np.rint((xy + .5) * scale - .5).astype(int), 0, len(pair.depth1) - 1).T
    return pair.depth1[y, x]


def run(args):
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    config = dict(size=args.size, budget=args.budget, device=device, torch=torch.__version__,
                  opencv=cv2.__version__, numpy=np.__version__, frames=args.frames,
                  sequences=args.sequences, detectors=args.detectors, exposure=args.exposure)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(config, flush=True)
    with (out / "features.csv").open("w", newline="", encoding="utf-8") as ft, \
         (out / "matches.csv").open("w", newline="", encoding="utf-8") as mt:
        fw = mw = None
        for sequence in args.sequences:
            for frame in args.frames:
                cache = {}
                for gap in (0, 1, 3):
                    other = frame + gap if gap else None
                    pair = load_pair(args.root, sequence, frame, other, size=args.size)
                    case = ("stereo" if not gap else f"t+{gap}")
                    meta = dict(sequence=sequence, frame=frame, case=case,
                                time1=pair.timestamp1, time2=pair.timestamp2)
                    a, b = [cv2.cvtColor(im, cv2.COLOR_GRAY2RGB) for im in (pair.gray1, pair.gray2)]
                    sample = {} if args.examples and frame == args.frames[0] else None
                    for name in args.detectors:
                        modes = METHODS[name]
                        if args.exposure:
                            modes = [*modes, *([] if "LK" in modes else ["LK"]), "LKExposure"]
                        if sequence == args.sequences[0] and frame == args.frames[0] and gap == 0:
                            f, _ = detect(a, name, args.budget)
                            g, _ = detect(b, name, args.budget)
                            for mode in modes:
                                match(f, g, a, b, mode)
                        if name not in cache:
                            cache[name] = detect(a, name, args.budget)
                        target = detect(b, name, args.budget)
                        feat, rows = score(pair, name, (a, b, cache[name], target), modes, sample)
                        if fw is None:
                            fw = csv.DictWriter(ft, fieldnames=[*meta, *feat])
                            mw = csv.DictWriter(mt, fieldnames=[*meta, *rows[0]])
                            fw.writeheader()
                            mw.writeheader()
                        fw.writerow({**meta, **feat})
                        mw.writerows({**meta, **row} for row in rows)
                    if sample is not None:
                        prefix = out / f"Moon_{sequence}_{frame}_{gap}"
                        for suffix, gray in zip(("A", "B"), (pair.gray1, pair.gray2)):
                            cv2.imencode(".png", gray)[1].tofile(f"{prefix}_{suffix}.png")
                        prefix.with_suffix(".json").write_text(json.dumps(sample, separators=(",", ":")))
                    ft.flush()
                    mt.flush()
                print(f"Moon_{sequence} {frame} complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", nargs="+", type=int, default=list(FRAMES))
    parser.add_argument("--sequences", nargs="+", type=int, default=list(range(1, 10)))
    parser.add_argument("--detectors", nargs="+", choices=list(METHODS),
                        default=[name for name in METHODS if name not in ("SuperPoint (Grid)", "SuperPoint (Adaptive)")])
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--budget", type=int, default=500)
    parser.add_argument("--exposure", action="store_true", help="Compare LK with optional exposure recovery")
    parser.add_argument("--examples", action="store_true", help="Save local PNGs and overlays for first source per ZIP")
    run(parser.parse_args())
