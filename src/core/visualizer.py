"""Visualization utilities clearly distinguishing matched vs. unmatched features."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .base import FeatureResult, MatchResult

# RGB color palette
COLOR_MATCHED = (0, 230, 118)       # Bright Green: matched / inlier features
COLOR_OUTLIER = (255, 167, 38)      # Orange: matched but rejected by RANSAC
COLOR_UNMATCHED = (239, 83, 80)     # Red: unmatched features
COLOR_SINGLE_FEAT = (0, 229, 255)   # Cyan: single-image extracted features
COLOR_LINE_MATCH = (0, 230, 118)    # Green: matched lines
COLOR_LINE_UNMATCH = (239, 83, 80)  # Red: unmatched lines


def _draw_legend(canvas: np.ndarray, items: list[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
    """Draw a compact semi-transparent legend bar at the top-left of the image."""
    out = canvas.copy()
    pad = 8
    item_h = 22
    box_w = 290
    box_h = pad * 2 + item_h * len(items)
    overlay = out.copy()
    cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (20, 20, 28), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)

    for i, (label, color) in enumerate(items):
        y = 10 + pad + i * item_h + 14
        cv2.circle(out, (26, y - 4), 5, color, -1, lineType=cv2.LINE_AA)
        cv2.putText(
            out,
            label,
            (40, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    return out


def draw_single_features(image_rgb: np.ndarray, feat: FeatureResult) -> np.ndarray:
    """Visualize extracted point or line features on a single image."""
    vis = image_rgb.copy()

    if feat.is_line_feature and feat.lines is not None:
        for line in feat.lines:
            x1, y1, x2, y2 = [int(round(v)) for v in line]
            cv2.line(vis, (x1, y1), (x2, y2), COLOR_SINGLE_FEAT, 2, lineType=cv2.LINE_AA)
            cv2.circle(vis, (x1, y1), 2, (255, 235, 59), -1, lineType=cv2.LINE_AA)
            cv2.circle(vis, (x2, y2), 2, (255, 235, 59), -1, lineType=cv2.LINE_AA)
        vis = _draw_legend(vis, [(f"Extracted Lines: {feat.num_features}", COLOR_SINGLE_FEAT)])
        return vis

    for pt in feat.keypoints:
        x, y = int(round(pt[0])), int(round(pt[1]))
        cv2.circle(vis, (x, y), 3, COLOR_SINGLE_FEAT, -1, lineType=cv2.LINE_AA)
        cv2.circle(vis, (x, y), 4, (15, 25, 35), 1, lineType=cv2.LINE_AA)

    vis = _draw_legend(vis, [(f"Extracted Keypoints: {feat.num_features}", COLOR_SINGLE_FEAT)])
    return vis


def draw_matches(
    img1_rgb: np.ndarray,
    img2_rgb: np.ndarray,
    feat1: Optional[FeatureResult],
    feat2: Optional[FeatureResult],
    match_res: MatchResult,
    show_unmatched: bool = True,
    show_lines: bool = True,
    show_outliers: bool = False,
) -> np.ndarray:
    """Side-by-side visualization distinguishing matched (green) vs unmatched (red) features."""
    h1, w1 = img1_rgb.shape[:2]
    h2, w2 = img2_rgb.shape[:2]
    gap = max(24, int(round(max(w1, w2) * 0.05)))
    offset_x2 = w1 + gap
    H = max(h1, h2)
    W = w1 + gap + w2

    canvas = np.full((H, W, 3), (15, 23, 42), dtype=np.uint8)
    canvas[:h1, :w1] = img1_rgb
    canvas[:h2, offset_x2 : offset_x2 + w2] = img2_rgb

    # Handle line feature matching visualization
    if match_res.matched_lines1 is not None and len(match_res.matched_lines1) > 0:
        matched_idx1 = set(match_res.matches[:, 0].tolist()) if len(match_res.matches) > 0 else set()
        matched_idx2 = set(match_res.matches[:, 1].tolist()) if len(match_res.matches) > 0 else set()

        if show_unmatched and feat1 is not None and feat1.lines is not None:
            for idx, l in enumerate(feat1.lines):
                if idx not in matched_idx1:
                    x1, y1, x2, y2 = [int(round(v)) for v in l]
                    cv2.line(canvas, (x1, y1), (x2, y2), COLOR_LINE_UNMATCH, 1, cv2.LINE_AA)
        if show_unmatched and feat2 is not None and feat2.lines is not None:
            for idx, l in enumerate(feat2.lines):
                if idx not in matched_idx2:
                    x1, y1, x2, y2 = [int(round(v)) for v in l]
                    cv2.line(canvas, (x1 + offset_x2, y1), (x2 + offset_x2, y2), COLOR_LINE_UNMATCH, 1, cv2.LINE_AA)

        for l1, l2 in zip(match_res.matched_lines1, match_res.matched_lines2):
            x1a, y1a, x2a, y2a = [int(round(v)) for v in l1]
            x1b, y1b, x2b, y2b = [int(round(v)) for v in l2]
            cv2.line(canvas, (x1a, y1a), (x2a, y2a), COLOR_LINE_MATCH, 2, cv2.LINE_AA)
            cv2.line(canvas, (x1b + offset_x2, y1b), (x2b + offset_x2, y2b), COLOR_LINE_MATCH, 2, cv2.LINE_AA)
            if show_lines:
                mx1, my1 = (x1a + x2a) // 2, (y1a + y2a) // 2
                mx2, my2 = (x1b + x2b) // 2 + offset_x2, (y1b + y2b) // 2
                cv2.line(canvas, (mx1, my1), (mx2, my2), (0, 200, 255), 1, cv2.LINE_AA)

        return _draw_legend(
            canvas,
            [
                (f"Matched Lines: {match_res.num_matches}", COLOR_LINE_MATCH),
                ("Unmatched Lines", COLOR_LINE_UNMATCH),
            ],
        )

    # Point feature matching visualization
    matched_idx1 = set()
    matched_idx2 = set()
    inlier_mask = (
        match_res.inlier_mask
        if match_res.inlier_mask is not None
        else np.ones((len(match_res.matched_kpts1),), dtype=bool)
    )

    if len(match_res.matches) > 0:
        for i, (idx1, idx2) in enumerate(match_res.matches):
            if inlier_mask[i]:
                matched_idx1.add(int(idx1))
                matched_idx2.add(int(idx2))

    # 1. Draw UNMATCHED keypoints first (red small circles)
    if show_unmatched:
        if feat1 is not None and len(feat1.keypoints) > 0:
            for idx, pt in enumerate(feat1.keypoints):
                if idx not in matched_idx1:
                    cv2.circle(canvas, (int(round(pt[0])), int(round(pt[1]))), 2, COLOR_UNMATCHED, -1, cv2.LINE_AA)
        if feat2 is not None and len(feat2.keypoints) > 0:
            for idx, pt in enumerate(feat2.keypoints):
                if idx not in matched_idx2:
                    cv2.circle(
                        canvas,
                        (int(round(pt[0])) + offset_x2, int(round(pt[1]))),
                        2,
                        COLOR_UNMATCHED,
                        -1,
                        cv2.LINE_AA,
                    )

    # 2. Draw RANSAC outliers (optional, orange)
    if show_outliers and len(match_res.matched_kpts1) > 0:
        for i in range(len(match_res.matched_kpts1)):
            if not inlier_mask[i]:
                p1 = (int(round(match_res.matched_kpts1[i, 0])), int(round(match_res.matched_kpts1[i, 1])))
                p2 = (int(round(match_res.matched_kpts2[i, 0])) + offset_x2, int(round(match_res.matched_kpts2[i, 1])))
                if show_lines:
                    cv2.line(canvas, p1, p2, COLOR_OUTLIER, 1, cv2.LINE_AA)
                cv2.circle(canvas, p1, 3, COLOR_OUTLIER, -1, cv2.LINE_AA)
                cv2.circle(canvas, p2, 3, COLOR_OUTLIER, -1, cv2.LINE_AA)

    # 3. Draw MATCHED / INLIER keypoints & lines (bright green)
    for i in range(len(match_res.matched_kpts1)):
        if not inlier_mask[i]:
            continue
        p1 = (int(round(match_res.matched_kpts1[i, 0])), int(round(match_res.matched_kpts1[i, 1])))
        p2 = (int(round(match_res.matched_kpts2[i, 0])) + offset_x2, int(round(match_res.matched_kpts2[i, 1])))
        if show_lines:
            cv2.line(canvas, p1, p2, COLOR_MATCHED, 1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 3, COLOR_MATCHED, -1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 3, COLOR_MATCHED, -1, cv2.LINE_AA)

    legend_items = [
        (f"Matched / Inliers: {match_res.num_inliers}", COLOR_MATCHED),
        ("Unmatched Features", COLOR_UNMATCHED),
    ]
    if show_outliers and match_res.num_matches > match_res.num_inliers:
        legend_items.append(
            (f"RANSAC Outliers: {match_res.num_matches - match_res.num_inliers}", COLOR_OUTLIER)
        )

    return _draw_legend(canvas, legend_items)
