"""Classical CV & SLAM feature extractors (OpenCV-based)."""

from __future__ import annotations

import cv2
import numpy as np

from src.core.base import BaseExtractor, FeatureResult
from src.core.registry import REGISTRY


def _to_gray(image_rgb: np.ndarray) -> np.ndarray:
    if image_rgb.ndim == 2:
        return image_rgb
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)


def _cv_kpts_to_array(kpts) -> tuple[np.ndarray, np.ndarray]:
    if not kpts:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    pts = np.array([kp.pt for kp in kpts], dtype=np.float32)
    scores = np.array([kp.response for kp in kpts], dtype=np.float32)
    return pts, scores


def _limit_cv_features(kpts, desc, max_keypoints: int):
    """OpenCV can exceed nfeatures when multiple responses tie at the cutoff."""
    if len(kpts) <= max_keypoints:
        return kpts, desc
    order = np.argsort([-kp.response for kp in kpts], kind="stable")[:max_keypoints]
    return [kpts[i] for i in order], desc[order] if desc is not None else None


@REGISTRY.register_extractor
class ORBExtractor(BaseExtractor):
    name = "ORB"
    category = "Classical"
    descriptor_type = "binary"
    description = "ORB-SLAM 系列核心特征：FAST 角点 + 旋转 BRIEF 二进制描述子，速度极快。"

    def extract(self, image_rgb: np.ndarray, max_keypoints: int = 1000) -> FeatureResult:
        gray = _to_gray(image_rgb)
        orb = cv2.ORB_create(nfeatures=max_keypoints)
        kpts, desc = orb.detectAndCompute(gray, None)
        kpts, desc = _limit_cv_features(kpts, desc, max_keypoints)
        pts, scores = _cv_kpts_to_array(kpts)
        return FeatureResult(
            keypoints=pts,
            descriptors=desc,
            scores=scores,
            descriptor_type=self.descriptor_type,
            image_size=(gray.shape[1], gray.shape[0]),
            extra={"cv_kpts": kpts},
        )


@REGISTRY.register_extractor
class SIFTExtractor(BaseExtractor):
    name = "SIFT"
    category = "Classical"
    descriptor_type = "sift"
    description = "经典尺度与旋转不变浮点特征，支持 BF-L2、FLANN 以及 LightGlue 匹配。"

    def extract(self, image_rgb: np.ndarray, max_keypoints: int = 1000) -> FeatureResult:
        gray = _to_gray(image_rgb)
        sift = cv2.SIFT_create(nfeatures=max_keypoints)
        kpts, desc = sift.detectAndCompute(gray, None)
        kpts, desc = _limit_cv_features(kpts, desc, max_keypoints)
        pts, scores = _cv_kpts_to_array(kpts)
        scales = np.array([kp.size for kp in kpts], dtype=np.float32) if kpts else np.zeros((0,), dtype=np.float32)
        oris = np.array([kp.angle for kp in kpts], dtype=np.float32) if kpts else np.zeros((0,), dtype=np.float32)
        return FeatureResult(
            keypoints=pts,
            descriptors=desc.astype(np.float32) if desc is not None else None,
            scores=scores,
            descriptor_type=self.descriptor_type,
            image_size=(gray.shape[1], gray.shape[0]),
            extra={"cv_kpts": kpts, "scales": scales, "oris": oris},
        )


@REGISTRY.register_extractor
class AKAZEExtractor(BaseExtractor):
    name = "AKAZE"
    category = "Classical"
    descriptor_type = "binary"
    description = "非线性尺度空间二进制特征，边缘保持与鲁棒性优于 ORB。"

    def extract(self, image_rgb: np.ndarray, max_keypoints: int = 1000) -> FeatureResult:
        gray = _to_gray(image_rgb)
        if hasattr(cv2, "AKAZE_create"):
            akaze = cv2.AKAZE_create()
        elif hasattr(cv2, "xfeatures2d") and hasattr(cv2.xfeatures2d, "AKAZE_create"):
            akaze = cv2.xfeatures2d.AKAZE_create()
        else:
            raise ImportError("当前 OpenCV 版本未包含 AKAZE，请安装 `opencv-contrib-python`。")
        kpts, desc = akaze.detectAndCompute(gray, None)
        kpts, desc = _limit_cv_features(kpts, desc, max_keypoints)
        pts, scores = _cv_kpts_to_array(kpts)
        return FeatureResult(
            keypoints=pts,
            descriptors=desc,
            scores=scores,
            descriptor_type=self.descriptor_type,
            image_size=(gray.shape[1], gray.shape[0]),
        )


@REGISTRY.register_extractor
class BRISKExtractor(BaseExtractor):
    name = "BRISK"
    category = "Classical"
    descriptor_type = "binary"
    description = "OKVIS / OKVIS2 常用多尺度二进制特征，兼顾速度与尺度不变性。"

    def extract(self, image_rgb: np.ndarray, max_keypoints: int = 1000) -> FeatureResult:
        gray = _to_gray(image_rgb)
        if hasattr(cv2, "BRISK_create"):
            brisk = cv2.BRISK_create()
        elif hasattr(cv2, "xfeatures2d") and hasattr(cv2.xfeatures2d, "BRISK_create"):
            brisk = cv2.xfeatures2d.BRISK_create()
        else:
            raise ImportError("当前 OpenCV 版本未包含 BRISK，请安装 `opencv-contrib-python`。")
        kpts, desc = brisk.detectAndCompute(gray, None)
        kpts, desc = _limit_cv_features(kpts, desc, max_keypoints)
        pts, scores = _cv_kpts_to_array(kpts)
        return FeatureResult(
            keypoints=pts,
            descriptors=desc,
            scores=scores,
            descriptor_type=self.descriptor_type,
            image_size=(gray.shape[1], gray.shape[0]),
        )


@REGISTRY.register_extractor
class GFTTExtractor(BaseExtractor):
    name = "GFTT (Shi-Tomasi)"
    category = "Classical"
    descriptor_type = "none"
    description = "VINS-Mono / OpenVINS / Kimera-VIO 经典角点检测器，常搭配 LK 稀疏光流使用。"

    def extract(self, image_rgb: np.ndarray, max_keypoints: int = 1000) -> FeatureResult:
        gray = _to_gray(image_rgb)
        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=max_keypoints,
            qualityLevel=0.01,
            minDistance=10,
            blockSize=3,
        )
        if corners is None:
            pts = np.zeros((0, 2), dtype=np.float32)
        else:
            pts = corners.reshape(-1, 2).astype(np.float32)
        return FeatureResult(
            keypoints=pts,
            descriptors=None,
            scores=np.ones((len(pts),), dtype=np.float32),
            descriptor_type=self.descriptor_type,
            image_size=(gray.shape[1], gray.shape[0]),
        )


@REGISTRY.register_extractor
class FASTExtractor(BaseExtractor):
    name = "FAST"
    category = "Classical"
    descriptor_type = "none"
    description = "Basalt / OpenVINS 极速角点检测器，适合高帧率光流追踪。"

    def extract(self, image_rgb: np.ndarray, max_keypoints: int = 1000) -> FeatureResult:
        gray = _to_gray(image_rgb)
        fast = cv2.FastFeatureDetector_create(threshold=20, nonmaxSuppression=True)
        kpts = fast.detect(gray, None)
        if kpts and len(kpts) > max_keypoints:
            kpts = sorted(kpts, key=lambda k: k.response, reverse=True)[:max_keypoints]
        pts, scores = _cv_kpts_to_array(kpts)
        return FeatureResult(
            keypoints=pts,
            descriptors=None,
            scores=scores,
            descriptor_type=self.descriptor_type,
            image_size=(gray.shape[1], gray.shape[0]),
        )


@REGISTRY.register_extractor
class FASTBRIEFExtractor(BaseExtractor):
    name = "FAST + BRIEF"
    category = "Classical"
    descriptor_type = "binary"
    description = "FAST 角点检测 + BRIEF 二进制描述子（无旋转不变性），速度极快，适合搭配 BF-Hamming。"

    def extract(self, image_rgb: np.ndarray, max_keypoints: int = 1000) -> FeatureResult:
        if not hasattr(cv2, "xfeatures2d") or not hasattr(cv2.xfeatures2d, "BriefDescriptorExtractor_create"):
            raise ImportError("需要安装 `opencv-contrib-python` 才能使用 BRIEF 描述子。")

        gray = _to_gray(image_rgb)
        fast = cv2.FastFeatureDetector_create(threshold=20, nonmaxSuppression=True)
        kpts = fast.detect(gray, None)
        if kpts and len(kpts) > max_keypoints:
            kpts = sorted(kpts, key=lambda k: k.response, reverse=True)[:max_keypoints]

        brief = cv2.xfeatures2d.BriefDescriptorExtractor_create()
        kpts, desc = brief.compute(gray, kpts)
        pts, scores = _cv_kpts_to_array(kpts)
        return FeatureResult(
            keypoints=pts,
            descriptors=desc,
            scores=scores,
            descriptor_type=self.descriptor_type,
            image_size=(gray.shape[1], gray.shape[0]),
        )


@REGISTRY.register_extractor
class LSDExtractor(BaseExtractor):
    name = "LSD (Line)"
    category = "Line"
    descriptor_type = "line"
    description = "PL-SLAM 经典线段检测器（Line Segment Detector），适合弱纹理人造结构场景。"

    def extract(self, image_rgb: np.ndarray, max_keypoints: int = 1000) -> FeatureResult:
        gray = _to_gray(image_rgb)
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines, _, _, _ = lsd.detect(gray)
        if lines is None:
            arr = np.zeros((0, 4), dtype=np.float32)
        else:
            arr = lines.reshape(-1, 4).astype(np.float32)
            # Filter very short segments and keep top-N longest
            lengths = np.hypot(arr[:, 2] - arr[:, 0], arr[:, 3] - arr[:, 1])
            keep = lengths >= 15.0
            arr = arr[keep]
            lengths = lengths[keep]
            if len(arr) > max_keypoints:
                order = np.argsort(-lengths)[:max_keypoints]
                arr = arr[order]

        # Build lightweight geometric + appearance descriptor per line for matching
        line_descs = _compute_line_descriptors(gray, arr)
        return FeatureResult(
            keypoints=np.zeros((0, 2), dtype=np.float32),
            lines=arr,
            line_descriptors=line_descs,
            descriptor_type=self.descriptor_type,
            image_size=(gray.shape[1], gray.shape[0]),
        )


def _compute_line_descriptors(gray: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Compute a fast, normalized gradient-band descriptor around each line segment."""
    if len(lines) == 0:
        return np.zeros((0, 32), dtype=np.float32)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    h, w = gray.shape[:2]
    descs = np.zeros((len(lines), 32), dtype=np.float32)

    for idx, (x1, y1, x2, y2) in enumerate(lines):
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy)) + 1e-6
        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux  # normal vector

        # Sample 8 points along the line, 2 bands on each side
        ts = np.linspace(0.1, 0.9, 8)
        feat = []
        for t in ts:
            cx, cy = x1 + t * dx, y1 + t * dy
            for offset in (-3.0, 3.0):
                sx = int(np.clip(round(cx + offset * nx), 0, w - 1))
                sy = int(np.clip(round(cy + offset * ny), 0, h - 1))
                g_par = gx[sy, sx] * ux + gy[sy, sx] * uy
                g_perp = gx[sy, sx] * nx + gy[sy, sx] * ny
                feat.extend([g_par, g_perp])
        vec = np.array(feat, dtype=np.float32)
        norm = float(np.linalg.norm(vec)) + 1e-6
        descs[idx] = vec / norm
    return descs
