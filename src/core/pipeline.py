"""Execution pipeline with accurate timing and optional RANSAC geometric verification."""

from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np

from .base import FeatureResult, MatchResult, PipelineMetrics
from .registry import REGISTRY


def _sync_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def get_device_str() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"cuda ({torch.cuda.get_device_name(0)})"
    except Exception:
        pass
    return "cpu"


def apply_ransac(match_result: MatchResult, reproj_threshold: float = 3.0) -> Tuple[MatchResult, float]:
    """Run Fundamental-Matrix RANSAC to filter geometric outliers."""
    t0 = time.perf_counter()
    if match_result.matched_lines1 is not None and len(match_result.matched_lines1) > 0:
        # Line matches do not use point-based F-matrix RANSAC here
        return match_result, 0.0

    kpts1 = match_result.matched_kpts1
    kpts2 = match_result.matched_kpts2
    if len(kpts1) < 8:
        match_result.inlier_mask = np.ones((len(kpts1),), dtype=bool)
        return match_result, (time.perf_counter() - t0) * 1000.0

    method = getattr(cv2, "USAC_MAGSAC", cv2.FM_RANSAC)
    _, mask = cv2.findFundamentalMat(kpts1, kpts2, method, reproj_threshold, 0.999)
    if mask is None:
        match_result.inlier_mask = np.zeros((len(kpts1),), dtype=bool)
    else:
        match_result.inlier_mask = mask.ravel().astype(bool)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return match_result, elapsed_ms


def _extract(extractor, image, budget, native_resolution):
    options = {}
    if native_resolution and extractor.descriptor_type in ("superpoint", "aliked", "disk"):
        options["native_resolution"] = True
    return extractor.extract(image, max_keypoints=budget, **options)


def run_extraction(
    image_rgb: np.ndarray,
    extractor_name: str,
    max_keypoints: int = 1000,
    native_resolution: bool = False,
) -> Tuple[FeatureResult, PipelineMetrics]:
    """Run single-image feature extraction with timing."""
    extractor = REGISTRY.get_extractor(extractor_name)
    _sync_cuda()
    t0 = time.perf_counter()
    feat = _extract(extractor, image_rgb, max_keypoints, native_resolution)
    _sync_cuda()
    t_ext = (time.perf_counter() - t0) * 1000.0

    metrics = PipelineMetrics(
        extract_time_ms=t_ext,
        extract_time_img1_ms=t_ext,
        total_time_ms=t_ext,
        num_features_img1=feat.num_features,
        extractor_name=extractor_name,
        matcher_name="N/A",
        device=get_device_str(),
    )
    return feat, metrics


def run_matching(
    img1_rgb: np.ndarray,
    img2_rgb: np.ndarray,
    extractor_name: str,
    matcher_name: str,
    max_keypoints: int = 1000,
    use_ransac: bool = True,
    ransac_thresh: float = 3.0,
    native_resolution: bool = False,
) -> Tuple[Optional[FeatureResult], Optional[FeatureResult], MatchResult, PipelineMetrics]:
    """Run two-image feature extraction and matching with detailed timing."""
    ok, msg = REGISTRY.check_compatibility(extractor_name, matcher_name)
    if not ok:
        raise ValueError(msg)

    matcher = REGISTRY.get_matcher(matcher_name)

    # End-to-end (detector-free) matchers such as LoFTR
    if matcher.is_end_to_end:
        _sync_cuda()
        t0 = time.perf_counter()
        match_res = matcher.match(None, None, img1_rgb=img1_rgb, img2_rgb=img2_rgb)
        _sync_cuda()
        t_match = (time.perf_counter() - t0) * 1000.0

        ransac_ms = 0.0
        if use_ransac:
            match_res, ransac_ms = apply_ransac(match_res, reproj_threshold=ransac_thresh)

        feat1 = FeatureResult(
            keypoints=match_res.matched_kpts1,
            image_size=(img1_rgb.shape[1], img1_rgb.shape[0]),
        )
        feat2 = FeatureResult(
            keypoints=match_res.matched_kpts2,
            image_size=(img2_rgb.shape[1], img2_rgb.shape[0]),
        )
        metrics = PipelineMetrics(
            extract_time_ms=0.0,
            match_time_ms=t_match,
            ransac_time_ms=ransac_ms,
            total_time_ms=t_match + ransac_ms,
            num_features_img1=len(match_res.matched_kpts1),
            num_features_img2=len(match_res.matched_kpts2),
            num_matches=match_res.num_matches,
            num_inliers=match_res.num_inliers,
            extractor_name=f"{matcher_name} (End-to-End)",
            matcher_name=matcher_name,
            device=get_device_str(),
            notes="端到端无检测器模式：特征提取与匹配在单一网络中联合完成。",
        )
        return feat1, feat2, match_res, metrics

    # Standard pipeline: extract -> match
    extractor = REGISTRY.get_extractor(extractor_name)

    _sync_cuda()
    t_e1_start = time.perf_counter()
    feat1 = _extract(extractor, img1_rgb, max_keypoints, native_resolution)
    _sync_cuda()
    t_e1 = (time.perf_counter() - t_e1_start) * 1000.0

    # Optical flow (e.g. GFTT + LK) only needs keypoints on image 1
    if matcher.category == "Optical Flow":
        feat2 = None
        t_e2 = 0.0
    else:
        _sync_cuda()
        t_e2_start = time.perf_counter()
        feat2 = _extract(extractor, img2_rgb, max_keypoints, native_resolution)
        _sync_cuda()
        t_e2 = (time.perf_counter() - t_e2_start) * 1000.0

    t_ext_total = t_e1 + t_e2

    _sync_cuda()
    t_m_start = time.perf_counter()
    match_res = matcher.match(feat1, feat2, img1_rgb=img1_rgb, img2_rgb=img2_rgb)
    _sync_cuda()
    t_match = (time.perf_counter() - t_m_start) * 1000.0

    ransac_ms = 0.0
    if use_ransac:
        match_res, ransac_ms = apply_ransac(match_res, reproj_threshold=ransac_thresh)

    if feat2 is None and match_res.all_kpts2 is not None:
        feat2 = FeatureResult(
            keypoints=match_res.all_kpts2,
            image_size=(img2_rgb.shape[1], img2_rgb.shape[0]),
        )

    metrics = PipelineMetrics(
        extract_time_ms=t_ext_total,
        extract_time_img1_ms=t_e1,
        extract_time_img2_ms=t_e2,
        match_time_ms=t_match,
        ransac_time_ms=ransac_ms,
        total_time_ms=t_ext_total + t_match + ransac_ms,
        num_features_img1=feat1.num_features,
        num_features_img2=feat2.num_features if feat2 is not None else match_res.num_matches,
        num_matches=match_res.num_matches,
        num_inliers=match_res.num_inliers,
        extractor_name=extractor_name,
        matcher_name=matcher_name,
        device=get_device_str(),
    )
    return feat1, feat2, match_res, metrics
