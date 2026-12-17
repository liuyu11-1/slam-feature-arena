"""Classical CV & SLAM feature matchers (BF, FLANN, KLT Optical Flow, Line Matcher)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from src.core.base import BaseMatcher, FeatureResult, MatchResult
from src.core.registry import REGISTRY
from src.exposure import recover


def _empty_match() -> MatchResult:
    return MatchResult(
        matches=np.zeros((0, 2), dtype=np.int32),
        matched_kpts1=np.zeros((0, 2), dtype=np.float32),
        matched_kpts2=np.zeros((0, 2), dtype=np.float32),
    )


@REGISTRY.register_matcher
class LKOpticalFlowMatcher(BaseMatcher):
    name = "LK Optical Flow (KLT)"
    compensate_exposure = False
    category = "Optical Flow"
    supported_descriptor_types = ("none", "binary", "sift", "float", "superpoint", "aliked", "disk", "xfeat")
    requires_images = True
    description = "金字塔 Lucas-Kanade 稀疏光流追踪（含前后向一致性检验），经典组合如 GFTT+LK、FAST+LK。"

    def match(
        self,
        feat1: Optional[FeatureResult],
        feat2: Optional[FeatureResult],
        img1_rgb: Optional[np.ndarray] = None,
        img2_rgb: Optional[np.ndarray] = None,
    ) -> MatchResult:
        if feat1 is None or img1_rgb is None or img2_rgb is None or len(feat1.keypoints) == 0:
            return _empty_match()

        gray1 = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2GRAY)

        p0 = feat1.keypoints.reshape(-1, 1, 2).astype(np.float32)
        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(gray1, gray2, p0, None, **lk_params)
        if p1 is None or st_fwd is None:
            return _empty_match()
        p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray2, gray1, p1, None, **lk_params)

        if p0_back is None or st_bwd is None:
            return _empty_match()

        fb_err = np.linalg.norm(p0.reshape(-1, 2) - p0_back.reshape(-1, 2), axis=1)
        h2, w2 = gray2.shape[:2]
        p1_flat = p1.reshape(-1, 2)
        in_bounds = (
            (p1_flat[:, 0] >= 0)
            & (p1_flat[:, 0] < w2)
            & (p1_flat[:, 1] >= 0)
            & (p1_flat[:, 1] < h2)
        )
        valid = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err < 1.5) & in_bounds

        valid_indices = np.where(valid)[0].astype(np.int32)
        mk2 = p1_flat[valid_indices]
        if self.compensate_exposure:
            valid_indices, mk2 = recover(gray1, gray2, p0, valid_indices, mk2)
        mk1 = feat1.keypoints[valid_indices]
        matches = np.stack([valid_indices, np.arange(len(valid_indices), dtype=np.int32)], axis=1)

        return MatchResult(
            matches=matches,
            matched_kpts1=mk1,
            matched_kpts2=mk2,
            all_kpts1=feat1.keypoints,
            all_kpts2=mk2,
        )


@REGISTRY.register_matcher
class ExposureLKMatcher(LKOpticalFlowMatcher):
    name = "LK + Exposure"
    description = "保留双向 LK 成功点。亮度变化明显时，用局部对比度归一化找回丢失点，并核验原图小块相关性。"
    compensate_exposure = True


@REGISTRY.register_matcher
class BFHammingMatcher(BaseMatcher):
    name = "BF-Hamming (Ratio Test)"
    category = "Classical"
    supported_descriptor_types = ("binary",)
    description = "汉明距离暴力匹配 + Lowe's Ratio Test，适用于 ORB / AKAZE / BRISK 二进制描述子。"

    def match(
        self,
        feat1: Optional[FeatureResult],
        feat2: Optional[FeatureResult],
        img1_rgb: Optional[np.ndarray] = None,
        img2_rgb: Optional[np.ndarray] = None,
    ) -> MatchResult:
        if (
            feat1 is None
            or feat2 is None
            or feat1.descriptors is None
            or feat2.descriptors is None
            or len(feat1.descriptors) < 2
            or len(feat2.descriptors) < 2
        ):
            return _empty_match()

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn = bf.knnMatch(feat1.descriptors, feat2.descriptors, k=2)
        good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
        if not good:
            return _empty_match()

        idx1 = np.array([m.queryIdx for m in good], dtype=np.int32)
        idx2 = np.array([m.trainIdx for m in good], dtype=np.int32)
        return MatchResult(
            matches=np.stack([idx1, idx2], axis=1),
            matched_kpts1=feat1.keypoints[idx1],
            matched_kpts2=feat2.keypoints[idx2],
        )


@REGISTRY.register_matcher
class BFL2Matcher(BaseMatcher):
    name = "BF-L2 (Ratio Test)"
    category = "Classical"
    supported_descriptor_types = ("sift", "float", "superpoint", "aliked", "disk", "xfeat")
    description = "欧氏距离暴力匹配 + Lowe's Ratio Test，适用于 SIFT 以及 SuperPoint / ALIKED / DISK / XFeat 等浮点描述子。"

    def match(
        self,
        feat1: Optional[FeatureResult],
        feat2: Optional[FeatureResult],
        img1_rgb: Optional[np.ndarray] = None,
        img2_rgb: Optional[np.ndarray] = None,
    ) -> MatchResult:
        if (
            feat1 is None
            or feat2 is None
            or feat1.descriptors is None
            or feat2.descriptors is None
            or len(feat1.descriptors) < 2
            or len(feat2.descriptors) < 2
        ):
            return _empty_match()

        d1 = feat1.descriptors.astype(np.float32)
        d2 = feat2.descriptors.astype(np.float32)
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        knn = bf.knnMatch(d1, d2, k=2)
        good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.80 * n.distance]
        if not good:
            return _empty_match()

        idx1 = np.array([m.queryIdx for m in good], dtype=np.int32)
        idx2 = np.array([m.trainIdx for m in good], dtype=np.int32)
        return MatchResult(
            matches=np.stack([idx1, idx2], axis=1),
            matched_kpts1=feat1.keypoints[idx1],
            matched_kpts2=feat2.keypoints[idx2],
        )


@REGISTRY.register_matcher
class MNNRatioMatcher(BaseMatcher):
    name = "MNN + Ratio"
    category = "Classical"
    supported_descriptor_types = ("binary", *BFL2Matcher.supported_descriptor_types)
    description = "正向最近邻通过 0.8 比率检验后，再要求反向最近邻一致。二进制用汉明距离，浮点用 L2。"

    def match(
        self,
        feat1: Optional[FeatureResult],
        feat2: Optional[FeatureResult],
        img1_rgb: Optional[np.ndarray] = None,
        img2_rgb: Optional[np.ndarray] = None,
    ) -> MatchResult:
        if (
            feat1 is None
            or feat2 is None
            or feat1.descriptors is None
            or feat2.descriptors is None
            or len(feat1.descriptors) == 0
            or len(feat2.descriptors) < 2
        ):
            return _empty_match()

        binary = feat1.descriptor_type == "binary"
        dtype = np.uint8 if binary else np.float32
        d1 = np.ascontiguousarray(feat1.descriptors, dtype=dtype)
        d2 = np.ascontiguousarray(feat2.descriptors, dtype=dtype)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING if binary else cv2.NORM_L2)
        forward = bf.knnMatch(d1, d2, k=2)
        reverse = {m.queryIdx: m.trainIdx for m in bf.match(d2, d1)}
        pairs = []
        for neighbors in forward:
            if len(neighbors) == 2:
                first, second = neighbors
                if first.distance < 0.8 * second.distance and reverse.get(first.trainIdx) == first.queryIdx:
                    pairs.append((first.queryIdx, first.trainIdx))

        indices = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
        return MatchResult(
            matches=indices,
            matched_kpts1=feat1.keypoints[indices[:, 0]],
            matched_kpts2=feat2.keypoints[indices[:, 1]],
        )


@REGISTRY.register_matcher
class FLANNMatcher(BaseMatcher):
    name = "FLANN (KD-Tree / LSH)"
    category = "Classical"
    supported_descriptor_types = ("binary", "sift", "float", "superpoint", "aliked", "disk", "xfeat")
    description = "快速近似最近邻匹配，自动对浮点描述子使用 KD-Tree、对二进制描述子使用 LSH。"

    def match(
        self,
        feat1: Optional[FeatureResult],
        feat2: Optional[FeatureResult],
        img1_rgb: Optional[np.ndarray] = None,
        img2_rgb: Optional[np.ndarray] = None,
    ) -> MatchResult:
        if (
            feat1 is None
            or feat2 is None
            or feat1.descriptors is None
            or feat2.descriptors is None
            or len(feat1.descriptors) < 2
            or len(feat2.descriptors) < 2
        ):
            return _empty_match()

        if feat1.descriptor_type == "binary":
            index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
            search_params = dict(checks=50)
            d1, d2 = feat1.descriptors, feat2.descriptors
        else:
            index_params = dict(algorithm=1, trees=5)
            search_params = dict(checks=50)
            d1 = feat1.descriptors.astype(np.float32)
            d2 = feat2.descriptors.astype(np.float32)

        flann = cv2.FlannBasedMatcher(index_params, search_params)
        knn = flann.knnMatch(d1, d2, k=2)
        good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.78 * n.distance]
        if not good:
            return _empty_match()

        idx1 = np.array([m.queryIdx for m in good], dtype=np.int32)
        idx2 = np.array([m.trainIdx for m in good], dtype=np.int32)
        return MatchResult(
            matches=np.stack([idx1, idx2], axis=1),
            matched_kpts1=feat1.keypoints[idx1],
            matched_kpts2=feat2.keypoints[idx2],
        )


@REGISTRY.register_matcher
class LineDescriptorMatcher(BaseMatcher):
    name = "Line-Band Matcher"
    category = "Classical"
    supported_descriptor_types = ("line",)
    description = "面向 LSD 线段特征的梯度带描述子互近邻匹配器。"

    def match(
        self,
        feat1: Optional[FeatureResult],
        feat2: Optional[FeatureResult],
        img1_rgb: Optional[np.ndarray] = None,
        img2_rgb: Optional[np.ndarray] = None,
    ) -> MatchResult:
        if (
            feat1 is None
            or feat2 is None
            or feat1.lines is None
            or feat2.lines is None
            or feat1.line_descriptors is None
            or feat2.line_descriptors is None
            or len(feat1.lines) == 0
            or len(feat2.lines) == 0
        ):
            return _empty_match()

        sim = feat1.line_descriptors @ feat2.line_descriptors.T
        nn12 = np.argmax(sim, axis=1)
        nn21 = np.argmax(sim, axis=0)

        pairs = []
        for i, j in enumerate(nn12):
            if nn21[j] == i and sim[i, j] > 0.75:
                pairs.append((i, int(j)))

        if not pairs:
            return _empty_match()

        matches = np.array(pairs, dtype=np.int32)
        return MatchResult(
            matches=matches,
            matched_kpts1=np.zeros((0, 2), dtype=np.float32),
            matched_kpts2=np.zeros((0, 2), dtype=np.float32),
            matched_lines1=feat1.lines[matches[:, 0]],
            matched_lines2=feat2.lines[matches[:, 1]],
        )
