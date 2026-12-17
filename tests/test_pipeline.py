"""Smoke tests for core extraction, matching, timing, and visualization pipelines."""

from __future__ import annotations

import cv2
import numpy as np

import src  # noqa: F401
from src.core import REGISTRY, MatchResult, draw_matches, draw_single_features, run_extraction, run_matching
from src.core.visualizer import COLOR_MATCHED


def _make_synthetic_pair() -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic textured image pair with a known slight shift/rotation."""
    rng = np.random.default_rng(42)
    img1 = np.zeros((360, 480, 3), dtype=np.uint8)
    img1[:] = (30, 35, 45)
    for _ in range(45):
        x, y = int(rng.integers(40, 440)), int(rng.integers(40, 320))
        r = int(rng.integers(10, 32))
        color = tuple(int(c) for c in rng.integers(80, 255, size=3))
        cv2.rectangle(img1, (x - r, y - r), (x + r, y + r), color, 2)
        cv2.circle(img1, (x, y), max(3, r // 3), color, -1)

    M = cv2.getRotationMatrix2D((240, 180), 5.0, 1.0)
    M[0, 2] += 12.0
    M[1, 2] += 6.0
    img2 = cv2.warpAffine(img1, M, (480, 360))
    return img1, img2


def test_classical_pipelines() -> None:
    img1, img2 = _make_synthetic_pair()

    # 1. Single-image extraction
    for ext in ["ORB", "SIFT", "GFTT (Shi-Tomasi)", "FAST", "LSD (Line)"]:
        feat, metrics = run_extraction(img1, ext, max_keypoints=500)
        vis = draw_single_features(img1, feat)
        assert vis.shape == img1.shape
        assert metrics.extract_time_ms >= 0.0
        assert 0 < feat.num_features <= 500, f"{ext} produced {feat.num_features} features"
        if feat.descriptors is not None:
            assert len(feat.descriptors) == feat.num_features

    # 2. Two-image matching combinations
    pairs = [
        ("ORB", "BF-Hamming (Ratio Test)"),
        ("ORB", "MNN + Ratio"),
        ("SIFT", "MNN + Ratio"),
        ("SIFT", "BF-L2 / MNN (Ratio Test)"),
        ("GFTT (Shi-Tomasi)", "LK Optical Flow (KLT)"),
        ("FAST", "LK Optical Flow (KLT)"),
        ("LSD (Line)", "Line-Band Matcher"),
    ]
    for ext, mat in pairs:
        f1, f2, mres, metrics = run_matching(img1, img2, ext, mat, max_keypoints=500, use_ransac=True)
        vis = draw_matches(img1, img2, f1, f2, mres, show_unmatched=True, show_lines=True)
        assert vis.shape[0] == max(img1.shape[0], img2.shape[0])
        # The two 480 px wide images have a 24 px separator.
        assert vis.shape[1] == img1.shape[1] + 24 + img2.shape[1]
        assert metrics.total_time_ms >= metrics.match_time_ms
        assert mres.num_matches > 0, f"{ext} + {mat} produced 0 matches"
        print(
            f"[PASS] {ext} + {mat}: "
            f"feats=({metrics.num_features_img1}, {metrics.num_features_img2}), "
            f"matches={metrics.num_matches}, inliers={metrics.num_inliers}, "
            f"ext={metrics.extract_time_ms:.2f}ms, mat={metrics.match_time_ms:.2f}ms, "
            f"total={metrics.total_time_ms:.2f}ms"
        )

    # 3. Compatibility check
    ok, _ = REGISTRY.check_compatibility("GFTT (Shi-Tomasi)", "BF-Hamming (Ratio Test)")
    assert not ok, "GFTT + BF-Hamming should be rejected as incompatible"
    print("[PASS] Incompatibility check passed.")


def test_matched_marker_accounts_for_separator():
    left = np.zeros((200, 320, 3), dtype=np.uint8)
    right = np.zeros((200, 640, 3), dtype=np.uint8)
    result = MatchResult(
        matches=np.array([[0, 0]], dtype=np.int32),
        matched_kpts1=np.array([[90, 125]], dtype=np.float32),
        matched_kpts2=np.array([[55, 125]], dtype=np.float32),
    )
    vis = draw_matches(left, right, None, None, result, show_lines=False)
    assert vis.shape[1] == 320 + 32 + 640
    np.testing.assert_array_equal(vis[125, 320 + 32 + 55], COLOR_MATCHED)
    np.testing.assert_array_equal(vis[125, 320 + 55], (0, 0, 0))


if __name__ == "__main__":
    test_classical_pipelines()
