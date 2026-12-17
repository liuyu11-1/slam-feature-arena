"""Optional brightness compensation for bidirectional Lucas-Kanade tracking.

The branch is selected from the two grayscale images. It does not inspect
matches, poses or sensor metadata. Works with just NumPy and OpenCV on ARM.
"""
import cv2
import numpy as np


def intensity_shift(a, b):
    """1-D Wasserstein distance between normalized brightness histograms."""
    def cdf(image):
        thumb = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA)
        hist = np.bincount(thumb.ravel(), minlength=256)
        return np.cumsum(hist) / thumb.size
    return float(np.abs(cdf(a) - cdf(b)).sum())


def standardize(gray):
    """Local contrast normalization with a 4-level noise floor."""
    x = gray.astype(np.float32)
    mu = cv2.blur(x, (31, 31))
    var = cv2.blur(x * x, (31, 31)) - mu * mu
    z = (x - mu) / np.sqrt(np.maximum(0., var) + 16.)
    return np.clip(127.5 + 42 * z, 0, 255).astype(np.uint8)


def compensate(a, b):
    """Pass through stable exposures. Normalize both images on a large shift."""
    if intensity_shift(a, b) <= 12.:
        return a, b, False
    return standardize(a), standardize(b), True


def patch_agreement(a, b, p, q, threshold=.60):
    """Keep normalized-flow candidates supported by original intensity patches."""
    if not len(p):
        return np.zeros(0, bool)
    grid = np.indices((11, 11), dtype=np.float32)[::-1].reshape(2, -1).T - 5

    def patches(image, pts):
        xy = np.ascontiguousarray(np.asarray(pts, np.float32).reshape(-1, 1, 2) + grid)
        v = cv2.remap(image, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        v = v.astype(np.float32)
        return v - v.mean(axis=1, keepdims=True)

    u = patches(a, p)
    v = patches(b, q)
    uu = np.sum(u * u, axis=1)
    vv = np.sum(v * v, axis=1)
    valid = (uu >= 121.) & (vv >= 121.)
    return valid & (np.sum(u * v, axis=1) >= threshold * np.sqrt(uu * vv))


def recover(a, b, points, ids, targets, shift=None):
    """Keep all successful raw LK tracks. Only try to rescue failed source points."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(ids) == len(points):
        return ids, targets
    if shift is None:
        shift = intensity_shift(a, b)
    if shift <= 12.:
        return ids, targets
    failed = np.ones(len(points), bool)
    failed[ids] = False
    candidates = np.flatnonzero(failed)
    p = points[candidates]
    first, second = standardize(a), standardize(b)
    options = dict(winSize=(21, 21), maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .01))
    q, f, _ = cv2.calcOpticalFlowPyrLK(first, second, p, None, **options)
    if q is None or f is None:
        return ids, targets
    back, r, _ = cv2.calcOpticalFlowPyrLK(second, first, q, None, **options)
    if back is None or r is None:
        return ids, targets
    ok = (f.ravel() == 1) & (r.ravel() == 1)
    ok &= ((q >= 0) & (q < b.shape[::-1])).all(axis=1)
    ok &= np.linalg.norm(back - p, axis=1) < 1.
    idx = np.flatnonzero(ok)
    idx = idx[patch_agreement(a, b, p[idx], q[idx], threshold=.80)]
    if not len(idx):
        return ids, targets
    keep = np.r_[ids, candidates[idx]].astype(ids.dtype, copy=False)
    order = np.argsort(keep)
    return keep[order], np.vstack([targets, q[idx]])[order]
