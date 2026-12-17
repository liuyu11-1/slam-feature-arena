"""Exposure compensation uses just the observed gray images, and agrees with the board runner."""
import cv2
import numpy as np

from deploy.atlas.run_dense import track
from src.core import FeatureResult, REGISTRY
from src.exposure import compensate, intensity_shift, patch_agreement, standardize


def test_flat_image_and_no_change():
    frame = np.full((150,240), 80, np.uint8)
    assert intensity_shift(frame, frame) == 0.
    assert intensity_shift(frame, frame + 15) == 15.
    a, b, used = compensate(frame, frame)
    assert not used and a is frame and b is frame
    assert np.all(standardize(frame) == 127)
    pts = np.array([[9,10], [18, 19]], np.float32)
    assert not patch_agreement(frame, frame, pts, pts).any()
    assert patch_agreement(frame, frame, pts[:0], pts[:0]).size == 0


def test_exposure_tracking_matches_board_on_shift():
    rng = np.random.default_rng(995)
    gray = rng.integers(0, 256, size=(240,384), dtype=np.uint8)
    gray = cv2.GaussianBlur(gray, (5,5), .9)
    offset = np.array([4., 2.], np.float32)
    moved = cv2.warpAffine(gray, np.array([[1.,0.,4.],[0.,1.,2.]]), (384,240),
                           borderMode=cv2.BORDER_REFLECT_101)
    dim = (moved * .42).astype(np.uint8)
    pts = cv2.goodFeaturesToTrack(gray, 200, .01, 7).reshape(-1, 2)
    pts = pts[((pts > 16) & (pts < [366,224])).all(axis=1)]
    matcher = REGISTRY.get_matcher("LK + Exposure")
    assert "LK + Exposure" in REGISTRY.get_compatible_matchers("SuperPoint (Adaptive)")
    rgb = lambda x: cv2.cvtColor(x, cv2.COLOR_GRAY2RGB)
    for other, expected in ((moved, False), (dim, True)):
        assert compensate(gray, other)[2] == expected
        ids, q = track(gray, other, pts, return_indices=True, compensate_exposure=True)
        assert len(q) >= .85 * len(pts)
        assert np.median(np.linalg.norm(q - pts[ids] - offset, axis=1)) < .1
        result = matcher.match(FeatureResult(pts), None, rgb(gray), rgb(other))
        np.testing.assert_array_equal(result.matches[:,0], ids)
        np.testing.assert_allclose(result.matched_kpts2, q, atol=1.e-4)
        ids0, q0 = track(gray, other, pts, return_indices=True)
        assert set(ids0) <= set(ids)
        np.testing.assert_array_equal(q[np.searchsorted(ids, ids0)], q0)
        if not expected:
            np.testing.assert_array_equal(ids0, ids)
            np.testing.assert_allclose(q0, q, atol=1.e-6)
