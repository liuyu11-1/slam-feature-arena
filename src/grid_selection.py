"""Score and tile based sparse feature selection. Only NumPy is required on the board."""
import numpy as np

SP_GRID_THRESHOLD = 1e-5


def superpoint_pool_size(budget):
    if budget < 1:
        raise ValueError("The feature budget must be positive")
    return max(3072, 6 * budget)


def _rounds(keypoints, scores, image_size):
    xy = np.clip((keypoints * 8 / image_size).astype(np.int32), 0, 7)
    cells = xy[:, 1] * 8 + xy[:, 0]
    order = np.lexsort((-scores, cells))
    starts = np.r_[True, np.diff(cells[order]) != 0]
    positions = np.arange(len(order))
    rounds = np.empty_like(order)
    rounds[order] = positions - np.maximum.accumulate(positions * starts)
    return rounds


def grid_indices(keypoints, scores, image_size, max_keypoints):
    """XFeat: take one point per occupied cell at a time, preferring high scores."""
    if max_keypoints <= 0:
        raise ValueError("The feature budget must be positive")
    if len(keypoints) <= max_keypoints:
        return np.arange(len(keypoints))
    return np.lexsort((-scores, _rounds(keypoints, scores, image_size)))[:max_keypoints]


def quota_indices(keypoints, scores, image_size, max_keypoints):
    """SuperPoint: seed each 8x8 tile, fill remaining slots by global score."""
    if max_keypoints <= 0:
        raise ValueError("The feature budget must be positive")
    order = np.argsort(-scores, kind="stable")
    if len(order) <= max_keypoints:
        return order
    quota = max(1, max_keypoints // 64)
    rounds = _rounds(keypoints, scores, image_size)
    chosen = rounds[order] < quota
    need = max_keypoints - np.count_nonzero(chosen)
    if need > 0:
        chosen[np.flatnonzero(~chosen)[:need]] = True
    return order[chosen][:max_keypoints]


def needs_grid(keypoints, image_size, budget):
    """Optional rover heuristic for a forward camera whose lower half sees terrain."""
    if budget <= 0 or min(image_size) <= 0:
        raise ValueError("Expected a positive budget and image dimensions")
    if len(keypoints) < .8 * budget:
        return True
    xy = np.clip((np.asarray(keypoints) * 8 / image_size).astype(np.int32), 0, 7)
    cells = np.bincount(xy[:, 0] + 8 * xy[:, 1], minlength=64)
    # With 500 points: 125 in the lower half and 32 tiles with >= 3 points.
    occupancy = max(1, min(3, budget // 128))
    goal = min(32, max(1, budget // (2 * occupancy)))
    return bool(cells[32:].sum() < .25 * budget or np.count_nonzero(cells >= occupancy) < goal)
