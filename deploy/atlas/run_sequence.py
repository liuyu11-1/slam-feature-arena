"""Track IDs across a directory of grayscale images using a static OM or ONNX keypoint model."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

if __package__:
    from .run_dense import decode, load_backend, preprocess, read_gray, size_stride, track
else:
    from run_dense import decode, load_backend, preprocess, read_gray, size_stride, track


def occupied(points, width, height):
    xy = np.clip((points * 8 / [width, height]).astype(np.int32), 0, 7)
    counts = np.bincount(8 * xy[:, 1] + xy[:, 0], minlength=64)
    return int((counts > 0).sum()), int((counts[32:] > 0).sum())


class SparseTracker:
    """Preserve surviving IDs and refresh with spaced candidates when support drops."""
    def __init__(self, budget=500, min_points=250, min_cells=24, interval=15, radius=5, rebalance=False,
                 exposure=False):
        if not 0 <= min_points <= budget or budget <= 0 or min_cells < 0 or min_cells > 64:
            raise ValueError("Invalid feature budget or coverage threshold")
        if not 1 <= interval or not 0 <= radius:
            raise ValueError("Interval must be positive and spacing must be nonnegative")
        self.budget = budget
        self.min_points = min_points
        self.min_cells = min_cells
        self.interval = interval
        self.radius = radius
        self.rebalance = rebalance
        self.exposure = exposure
        self.next_id = 0
        self.image = None
        self.frame = -1
        self.last = -1
        self.clear()

    def clear(self):
        self.xy = np.empty((0, 2), np.float32)
        self.ids = np.empty(0, np.int64)
        self.ages = np.empty(0, np.int32)
        self.image = None

    def _new(self, candidates, shape):
        h, w = shape
        free = np.ones((h, w), np.uint8)
        for x, y in np.rint(self.xy).astype(int):
            cv2.circle(free, (int(x), int(y)), self.radius, 0, -1)
        added = []
        room = self.budget if self.rebalance else self.budget - len(self.xy)
        if room == 0:
            return 0
        candidates = np.asarray(candidates, np.float32).reshape(-1, 2)
        ok = np.isfinite(candidates).all(1) & (candidates >= 0).all(1) & (candidates < (w, h)).all(1)
        for point in candidates[ok]:
            x, y = np.rint(point).astype(int)
            if x < w and y < h and free[y, x]:
                cv2.circle(free, (int(x), int(y)), self.radius, 0, -1)
                added.append(point)
                if len(added) == room:
                    break
        n = len(added)
        if n and self.rebalance:
            # Old points are ordered by creation time, new candidates by detector score.
            # Protect a quota per tile, then keep the oldest remaining tracks.
            candidates = np.asarray(added, np.float32)
            old = len(self.xy)
            combined = np.vstack([self.xy, candidates])
            cell = np.clip((combined * 8 / [w, h]).astype(np.int32), 0, 7)
            label = cell[:, 1] * 8 + cell[:, 0]
            order = np.argsort(label, kind="stable")
            starts = np.r_[True, np.diff(label[order]) != 0]
            ranks = np.arange(len(order))
            slots = ranks - np.maximum.accumulate(starts * ranks)
            keep = np.zeros(len(order), bool)
            keep[order[slots < self.budget // 64]] = True
            keep[np.flatnonzero(~keep)[:self.budget - int(keep.sum())]] = True
            self.xy = self.xy[keep[:old]]
            self.ids = self.ids[keep[:old]]
            self.ages = self.ages[keep[:old]]
            added = candidates[keep[old:]]
            n = len(added)
        if n:
            self.xy = np.vstack([self.xy, np.asarray(added, np.float32)])
            self.ids = np.r_[self.ids, np.arange(self.next_id, self.next_id + n, dtype=np.int64)]
            self.ages = np.r_[self.ages, np.ones(n, np.int32)]
            self.next_id += n
        return n

    def advance(self, gray, detect, reset=False):
        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError("Expected a grayscale uint8 image")
        h, w = gray.shape
        self.frame += 1
        if reset or (self.image is not None and gray.shape != self.image.shape):
            self.clear()
        initial = self.image is None
        if not initial:
            indices, self.xy = track(self.image, gray, self.xy, return_indices=True,
                                     compensate_exposure=self.exposure)
            self.ids = self.ids[indices]
            self.ages = self.ages[indices] + 1
        survivors = len(self.xy)
        tracked_low = int((self.xy[:, 1] >= h/2).sum())
        support, _ = occupied(self.xy, w, h)
        update = (initial or not survivors or survivors < self.min_points or support < self.min_cells
                  or self.frame - self.last >= self.interval)
        update = update and (self.rebalance or survivors < self.budget)
        added = 0
        if update:
            added = self._new(detect(gray), gray.shape)
            self.last = self.frame
        self.image = gray.copy()
        cells, low_cells = occupied(self.xy, w, h)
        return dict(frame=self.frame, reset=int(initial), detect=int(update), survivors=survivors,
                    tracked_low=tracked_low, tracked_cells=support, added=added, points=len(self.xy),
                    retired=survivors + added - len(self.xy),
                    low=int((self.xy[:, 1] >= h/2).sum()), cells=cells, low_cells=low_cells,
                    age5=int((self.ages >= 6).sum()), age15=int((self.ages >= 16).sum()),
                    age45=int((self.ages >= 46).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("folder", type=Path, help="One camera, names in lexical time order")
    p.add_argument("--pattern", default="*.png")
    p.add_argument("--size", nargs=2, type=int, default=(640,360))
    p.add_argument("--extractor", choices=["superpoint", "xfeat"], default="superpoint")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--grid", action="store_true")
    p.add_argument("--auto-grid", action="store_true", help="Switch to grid selection when support is sparse")
    p.add_argument("--exposure", action="store_true", help="Use optional brightness compensation for LK")
    p.add_argument("--rebalance", action="store_true", help="Reserve tracking slots per tile at refresh")
    p.add_argument("--min-points", type=int, default=250)
    p.add_argument("--min-cells", type=int, default=24)
    p.add_argument("--top-k", type=int, default=500)
    p.add_argument("--interval", type=int, default=15)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tracks", type=Path, help="Optional CSV containing every track ID and location")
    args = p.parse_args()
    if args.auto_grid and (args.grid or args.extractor != "superpoint"):
        p.error("--auto-grid requires SuperPoint without --grid")
    stride = size_stride(args.extractor)
    if any(v < 32 or v % stride for v in args.size):
        p.error(f"Model dimensions must be >=32 and divisible by {stride}")
    paths = sorted(args.folder.glob(args.pattern))
    if not paths:
        p.error("No input images found")
    infer = load_backend(args.model, args.size, args.device)
    def detector(gray):
        xy, scores, _ = decode(infer(preprocess(gray, args.extractor)), args.extractor, args.top_k,
                               descriptors=False, grid=args.grid, auto_grid=args.auto_grid)
        return xy[np.argsort(-scores, kind="stable")]

    detector(read_gray(paths[0], args.size))
    tracker = SparseTracker(args.top_k, args.min_points, args.min_cells, args.interval,
                            rebalance=args.rebalance, exposure=args.exposure)
    details = None
    if args.tracks:
        args.tracks.parent.mkdir(parents=True, exist_ok=True)
        details = args.tracks.open("w", newline="", encoding="utf8")
        xy_out = csv.writer(details)
        xy_out.writerow(["frame", "id", "x", "y", "age"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    times = []
    calls = 0
    try:
        with args.out.open("w", newline="", encoding="utf8") as file:
            for i, path in enumerate(paths):
                image = read_gray(path, args.size)
                begin = perf_counter()
                stats = tracker.advance(image, detector)
                elapsed = 1000 * (perf_counter() - begin)
                stats.update(file=path.name, elapsed_ms=round(elapsed, 4))
                times.append(elapsed)
                calls += stats["detect"]
                if i == 0:
                    writer = csv.DictWriter(file, fieldnames=list(stats))
                    writer.writeheader()
                writer.writerow(stats)
                if details:
                    xy_out.writerows((i, int(k), round(float(x), 4), round(float(y), 4), int(age))
                                      for k, (x, y), age in zip(tracker.ids, tracker.xy, tracker.ages))
    finally:
        if details:
            details.close()
    print(json.dumps(dict(frames=len(times), model_calls=calls, grid=args.grid, auto_grid=args.auto_grid,
                          rebalance=args.rebalance, exposure=args.exposure,
                          backend="MindX OM" if args.model.suffix.lower() == ".om" else "ORT CPU",
                          p50_ms=round(float(np.median(times)), 3),
                          p95_ms=round(float(np.percentile(times, 95)), 3))))


if __name__ == "__main__":
    main()
