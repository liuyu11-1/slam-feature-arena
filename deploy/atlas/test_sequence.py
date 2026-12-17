"""Offline tracker lifecycle tests. No NPU or weights required."""
import cv2
import numpy as np
import pytest

from deploy.atlas.run_sequence import SparseTracker


def test_track_ids_refresh_and_reset():
    a = np.random.default_rng(41).integers(0, 256, size=(120,160), dtype=np.uint8)
    b = cv2.warpAffine(a, np.array([[1.,0.,1.],[0.,1.,2.]]), (160,120), borderMode=cv2.BORDER_REFLECT)
    seed = np.array([[50,25],[51,25],[70,65],[95,93],[100,40]], np.float32)
    tracker = SparseTracker(budget=8, min_points=3, min_cells=1, interval=2)
    first = tracker.advance(a, lambda im: seed)
    assert first["detect"] == 1 and first["points"] == 4
    second = tracker.advance(b, lambda im: pytest.fail("unexpected model invocation"))
    assert second["detect"] == 0 and second["points"] == 4
    assert np.array_equal(tracker.ids, np.arange(4))
    np.testing.assert_allclose(tracker.xy, seed[[0,2,3,4]] + [1,2], atol=.1)
    third = tracker.advance(b, lambda im: np.array([[100,100],[100,100],[-4,50]]))
    assert third["detect"] == 1 and third["added"] == 1
    assert np.array_equal(tracker.ages, [3,3,3,3,1])
    fourth = tracker.advance(b, lambda im: seed, reset=True)
    assert fourth["survivors"] == 0 and tracker.ids.min() == 5


def test_empty_and_incorrect_input():
    detector = lambda im: np.empty((0,2))
    tracker = SparseTracker()
    frame = np.zeros((120,160), np.uint8)
    assert tracker.advance(frame, detector)["points"] == 0
    assert tracker.advance(frame, detector)["survivors"] == 0
    with pytest.raises(ValueError):
        tracker.advance(frame.astype(float), detector)
    with pytest.raises(ValueError):
        SparseTracker(interval=0)

def test_refresh_reclaims_crowded_tiles_without_losing_oldest_id():
    frame = np.random.default_rng(7).integers(0, 256, size=(240, 320), dtype=np.uint8)
    points = np.array([[41+(n%8)*5, 31+(n//8)*3] for n in range(64)], dtype=np.float32)
    candidates = np.array([[20+40*x,15+30*y] for y in range(8) for x in range(8)], dtype=np.float32)
    tracker = SparseTracker(budget=64, min_points=16, interval=1, radius=1, rebalance=True)
    first = tracker.advance(frame, lambda im: points)
    assert first["points"] == 64 and first["cells"] == 1
    result = tracker.advance(frame, lambda im: candidates)
    assert result["points"] == 64 and result["cells"] == 64
    assert result["retired"] == 63 and result["added"] == 63
    assert tracker.ids[0] == 0 and tracker.ages[0] == 2
    assert len(np.unique(tracker.ids)) == 64
    result = tracker.advance(frame, lambda im: [])
    assert result["retired"] == 0 and result["points"] == 64
