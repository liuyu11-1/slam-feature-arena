"""Sparse SuperPoint and XFeat on ONNX Runtime CPU or Atlas MindX."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def size_stride(extractor):
    if extractor not in ("superpoint", "xfeat"):
        raise ValueError(f"Unknown extractor: {extractor}")
    return 8 if extractor == "superpoint" else 32


@lru_cache(maxsize=2)
def _helper(name):
    """Find the small CPU helpers in either the standalone kit or this repo."""
    import importlib.util
    here = Path(__file__).resolve().parent
    file = here / (name + ".py")
    if not file.is_file():
        file = here.parent.parent / "src" / (name + ".py")
    if not file.is_file():
        raise FileNotFoundError(f"Copy src/{name}.py next to run_dense.py to use this option")
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _grid_selector():
    return _helper("grid_selection")


def read_gray(path, size):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def preprocess(gray, extractor):
    """Only the exported XFeat model needs instance normalization on the CPU."""
    x = gray.astype(np.float32) / 255.0
    if extractor == "xfeat":
        x -= x.mean(dtype=np.float64)
        x /= np.sqrt(np.mean(x * x, dtype=np.float64) + 1e-5)
    return np.ascontiguousarray(x[None, None])


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _sample(grid, points, mode):
    """Reproduce each model's grid_sample coordinates and interpolation, zero padded."""
    h, w = grid.shape[:2]
    shape = np.array([w, h], dtype=np.float32)
    if mode == "superpoint":  # bilinear, align_corners=True
        xy = (points - 3.5) / (shape * 8 - 4.5) * (shape - 1)
    else:  # XFeat scores and descriptors, align_corners=False
        xy = points / (shape * 8 - 1) * shape - 0.5
    base = np.floor(xy).astype(np.int32)
    fraction = xy - base.astype(np.float32)
    if mode == "xfeat":
        # PyTorch bicubic kernel, alpha = -0.75.
        def near(t):
            return (1.25 * t - 2.25) * t * t + 1

        def far(t):
            return ((-0.75 * t + 3.75) * t - 6) * t + 3

        t = fraction
        weights = [far(t + 1), near(t), near(1 - t), far(2 - t)]
        margin = 2
    else:
        weights = [1 - fraction, fraction]
        margin = 1
    padded = np.pad(grid, ((margin, margin), (margin, margin), (0, 0)))
    x, y = (base + 1).T
    result = np.zeros((len(points), grid.shape[-1]), np.float32)
    for i, wy in enumerate(weights):
        for j, wx in enumerate(weights):
            result += padded[y + i, x + j] * (wy[:, 1] * wx[:, 0])[:, None]
    return result


def _superpoint_mask(heat, threshold=0.0005):
    kernel = np.ones((9, 9), np.uint8)
    peaks = heat == cv2.dilate(heat, kernel)
    # Two further passes recover isolated peaks after suppressing their neighbors.
    for _ in range(2):
        free = cv2.dilate(peaks.astype(np.uint8), kernel) == 0
        rest = heat * free
        peaks |= free & (rest == cv2.dilate(rest, kernel))
    peaks[:4] = peaks[-4:] = False
    peaks[:, :4] = peaks[:, -4:] = False
    return peaks & (heat > threshold)


def decode(outputs, extractor, top_k=500, descriptors=True, grid=False, auto_grid=False):
    """Decode static dense maps into variable-length (xy, scores, descriptors)."""
    size_stride(extractor)
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if auto_grid and (grid or extractor != "superpoint"):
        raise ValueError("Use auto_grid for SuperPoint only, without grid")
    # Bind by channel count so ATC output order does not affect decoding.
    maps = {a.shape[1]: a[0].astype(np.float32, copy=False) for a in outputs
            if a.ndim == 4 and a.shape[0] == 1}
    expected = {1, 64, 65} if extractor == "xfeat" else {256, 65}
    if extractor == "superpoint" and set(maps) == {65}:
        if descriptors:
            raise ValueError("Detector-only SuperPoint requires --matcher lk")
        expected = {65}
    if set(maps) != expected or len({a.shape[1:] for a in maps.values()}) != 1:
        raise ValueError(f"Invalid dense output shapes: {[a.shape for a in outputs]}")
    if not all(np.isfinite(a).all() for a in maps.values()):
        raise ValueError("Non-finite model output")
    logits = maps[65]
    _, h, w = logits.shape
    prob = np.exp(logits - logits.max(axis=0))
    prob /= prob.sum(axis=0)
    heat = prob[:64].reshape(8, 8, h, w).transpose(2, 0, 3, 1).reshape(h * 8, w * 8)
    if extractor == "superpoint":
        threshold = _grid_selector().SP_GRID_THRESHOLD if grid or auto_grid else 0.0005
        keep = _superpoint_mask(heat, threshold)
    else:
        keep = (heat > 0.05) & (heat == cv2.dilate(heat, np.ones((5, 5), np.uint8)))
        keep[0, 0] = False
        # At the last row/column the upstream nearest sampler rounds out of bounds.
        keep[-1, :] = False
        keep[:, -1] = False
    y, x = np.nonzero(keep)
    pts = np.column_stack([x, y]).astype(np.float32)
    scores = heat[y, x]
    if extractor == "xfeat":
        scores *= _sample(maps[1].transpose(1, 2, 0), pts, "reliability")[:, 0]
    if auto_grid:
        high = np.flatnonzero(scores > 0.0005)
        if len(high) > top_k:
            high = high[np.argsort(-scores[high], kind="stable")[:top_k]]
        grid = _grid_selector().needs_grid(pts[high], (w * 8, h * 8), top_k)
        if not grid:
            pts, scores = pts[high], scores[high]
    if grid:
        selector = _grid_selector()
        if extractor == "superpoint":
            pick = selector.quota_indices
            pool_size = selector.superpoint_pool_size(top_k)
        else:
            pick = selector.grid_indices
            pool_size = top_k * 4
        pool = np.argsort(-scores, kind="stable")[:pool_size]
        pool = pool[scores[pool] > 0]
        order = pool[pick(pts[pool], scores[pool], (8 * w, 8 * h), top_k)]
    elif extractor == "superpoint" and len(scores) <= top_k:
        order = np.arange(len(scores))
    else:
        order = np.argsort(-scores)[:top_k]
    order = order[scores[order] > 0]
    pts = pts[order]
    desc = None
    if descriptors:
        dense = _unit(maps[64 if extractor == "xfeat" else 256].transpose(1, 2, 0))
        desc = _unit(_sample(dense, pts, extractor))
    return pts, scores[order], desc


def load_backend(path, size, device=0):
    """Load one static model, with no implicit fallback from OM to CPU."""
    path = Path(path)
    if path.suffix.lower() == ".onnx":
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        node = session.get_inputs()[0]
        if tuple(node.shape) != (1, 1, size[1], size[0]):
            raise ValueError(f"Check --size W H against model input {node.shape}")
        return lambda x: session.run(None, {node.name: x})
    if path.suffix.lower() != ".om":
        raise ValueError("Expected .onnx or .om")
    from mindx.sdk import Tensor, base

    base.mx_init()
    model = base.model(modelPath=str(path), deviceId=device)

    def infer(x):
        arrays = []
        for tensor in model.infer([Tensor(x)]):
            tensor.to_host()
            arrays.append(np.array(tensor))
        if any(a.shape[-2:] != (size[1] // 8, size[0] // 8) for a in arrays):
            raise ValueError("Check --size W H against the compiled OM shape")
        return arrays
    return infer


def track(a, b, points, return_indices=False, compensate_exposure=False):
    """Bidirectional pyramidal LK. Keep in-bounds tracks with FB error < 1.5 px."""
    empty = np.empty((0, 2), np.float32)
    empty_result = (np.empty(0, np.int32), empty) if return_indices else (empty, empty)
    if len(points) == 0:
        return empty_result
    options = dict(winSize=(21, 21), maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01))
    q, forward, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, **options)
    if q is None:
        return empty_result
    p, backward, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **options)
    if p is None:
        return empty_result
    ok = (forward.ravel() == 1) & (backward.ravel() == 1)
    ok &= np.linalg.norm(points - p.reshape(-1, 2), axis=1) < 1.5
    q = q.reshape(-1, 2)
    ok &= ((q >= 0) & (q < b.shape[::-1])).all(axis=1)
    idx = np.flatnonzero(ok)
    q = q[idx]
    if compensate_exposure:
        idx, q = _helper("exposure").recover(a, b, points, idx, q)
    return (idx if return_indices else points[idx]), q


def match_descriptors(features, ratio):
    (a, _, da), (b, _, db) = features
    if not len(a) or len(b) < (2 if ratio else 1):
        return a[:0], b[:0]
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=not ratio)
    if ratio:
        reverse = {m.queryIdx: m.trainIdx for m in bf.match(db, da)}
        matches = [m for m, n in bf.knnMatch(da, db, k=2)
                   if m.distance < 0.8 * n.distance and reverse.get(m.trainIdx) == m.queryIdx]
    else:
        matches = bf.match(da, db)
    return a[[m.queryIdx for m in matches]], b[[m.trainIdx for m in matches]]


def run_pair(infer, images, extractor, top_k, matcher, grid=False, auto_grid=False, exposure=False):
    start = perf_counter()
    inference = 0.0
    features = []
    for gray in (images[:1] if matcher == "lk" else images):
        x = preprocess(gray, extractor)
        before = perf_counter()
        outputs = infer(x)
        inference += perf_counter() - before
        features.append(decode(outputs, extractor, top_k, descriptors=matcher != "lk",
                               grid=grid, auto_grid=auto_grid))
    middle = perf_counter()
    if matcher == "lk":
        p, q = track(*images, features[0][0], compensate_exposure=exposure)
    else:
        p, q = match_descriptors(features, matcher == "mnn-ratio")
    end = perf_counter()
    times = np.array([inference, middle - start - inference, end - middle, end - start]) * 1000
    return features, p, q, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("images", type=Path, nargs=2)
    parser.add_argument("--extractor", choices=("xfeat", "superpoint"), required=True)
    parser.add_argument("--size", type=int, nargs=2, default=(512, 512), metavar=("W", "H"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=500)
    parser.add_argument("--matcher", choices=("mnn-ratio", "mnn", "lk"),
                        help="Default: mnn-ratio for full models, lk for detector-only")
    parser.add_argument("--grid", action="store_true", help="Apply 8x8 spatial selection on CPU")
    parser.add_argument("--auto-grid", action="store_true", help="Select grid mode on sparse terrain views")
    parser.add_argument("--exposure", action="store_true", help="Use optional brightness compensation for LK")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--save", type=Path, help="Save features and matched XY arrays to NPZ")
    args = parser.parse_args()
    if args.auto_grid and (args.grid or args.extractor != "superpoint"):
        parser.error("--auto-grid requires SuperPoint without --grid")
    stride = size_stride(args.extractor)
    if args.repeat < 1 or args.top_k < 1 or any(v < 32 or v % stride for v in args.size):
        parser.error(f"Use positive --repeat, --top-k and --size dimensions >=32 divisible by {stride}")
    images = [read_gray(path, args.size) for path in args.images]
    infer = load_backend(args.model, args.size, args.device)
    probe = infer(preprocess(images[0], args.extractor))
    detector_only = len(probe) == 1 and probe[0].shape[1:2] == (65,)
    output_bytes = sum(a.nbytes for a in probe)
    del probe
    if detector_only and (args.extractor != "superpoint" or args.matcher not in (None, "lk")):
        parser.error("Detector-only SuperPoint requires --extractor superpoint --matcher lk")
    if args.matcher is None:
        args.matcher = "lk" if detector_only else "mnn-ratio"
    if args.exposure and args.matcher != "lk":
        parser.error("--exposure requires --matcher lk")
    timings = []
    for i in range(args.repeat + 1):
        features, p, q, times = run_pair(infer, images, args.extractor, args.top_k, args.matcher, args.grid, args.auto_grid, args.exposure)
        if i:
            timings.append(times)
    if args.save:
        arrays = {f"{key}{i}": value for i, feat in enumerate(features)
                  for key, value in zip(("xy", "scores", "descriptors"), feat) if value is not None}
        np.savez(args.save, matched0=p, matched1=q, size=args.size, **arrays)
    names = ["inference_io", "pre_post", "matching", "pair"]
    summary = {f"p{j}_ms": dict(zip(names, np.percentile(timings, j, axis=0).round(3).tolist()))
               for j in (50, 95)}
    print(json.dumps(dict(backend="MindX OM" if args.model.suffix.lower() == ".om" else "ORT CPU",
                          size=args.size, extractor=args.extractor, matcher=args.matcher,
                          detector_only=detector_only, grid=args.grid, auto_grid=args.auto_grid, exposure=args.exposure,
                          output_bytes_per_image=output_bytes,
                          top_k=args.top_k, repeat=args.repeat,
                          features=[len(f[0]) for f in features], matches=len(p), **summary)))


if __name__ == "__main__":
    main()
