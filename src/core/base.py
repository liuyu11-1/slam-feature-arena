"""Core data structures and abstract base classes for feature extraction and matching."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class FeatureResult:
    """Unified output of any feature extractor."""

    keypoints: np.ndarray  # (N, 2) float32 [x, y] for point features; empty (0, 2) for pure line extractors
    descriptors: Optional[np.ndarray] = None  # (N, D) float32 or uint8
    scores: Optional[np.ndarray] = None  # (N,) float32
    lines: Optional[np.ndarray] = None  # (M, 4) float32 [x1, y1, x2, y2] for line features
    line_descriptors: Optional[np.ndarray] = None  # (M, D_l)
    descriptor_type: str = "none"  # "float", "binary", "none", "line", "superpoint", "aliked", "disk", "xfeat"
    image_size: Tuple[int, int] = (0, 0)  # (width, height)
    extra: Dict[str, Any] = field(default_factory=dict)  # raw tensors / cv2 keypoints if needed

    @property
    def num_features(self) -> int:
        if self.lines is not None and len(self.lines) > 0 and len(self.keypoints) == 0:
            return int(len(self.lines))
        return int(len(self.keypoints))

    @property
    def is_line_feature(self) -> bool:
        return self.lines is not None and len(self.lines) > 0 and len(self.keypoints) == 0


@dataclass
class MatchResult:
    """Unified output of any feature matcher."""

    matches: np.ndarray  # (K, 2) int32 pairs of indices (idx1, idx2)
    matched_kpts1: np.ndarray  # (K, 2) float32
    matched_kpts2: np.ndarray  # (K, 2) float32
    inlier_mask: Optional[np.ndarray] = None  # (K,) bool after RANSAC geometric verification
    scores: Optional[np.ndarray] = None  # (K,) float32 confidence or inverse distance
    matched_lines1: Optional[np.ndarray] = None  # (K, 4) float32 for line matches
    matched_lines2: Optional[np.ndarray] = None  # (K, 4) float32 for line matches
    # For optical flow / detector-free methods that directly output tracked points
    all_kpts1: Optional[np.ndarray] = None
    all_kpts2: Optional[np.ndarray] = None

    @property
    def num_matches(self) -> int:
        if self.matched_lines1 is not None and len(self.matched_lines1) > 0:
            return int(len(self.matched_lines1))
        return int(len(self.matched_kpts1))

    @property
    def num_inliers(self) -> int:
        if self.inlier_mask is not None:
            return int(np.sum(self.inlier_mask))
        return self.num_matches


@dataclass
class PipelineMetrics:
    """Timing and count statistics for extraction and matching."""

    extract_time_ms: float = 0.0
    extract_time_img1_ms: float = 0.0
    extract_time_img2_ms: float = 0.0
    match_time_ms: float = 0.0
    ransac_time_ms: float = 0.0
    total_time_ms: float = 0.0
    num_features_img1: int = 0
    num_features_img2: int = 0
    num_matches: int = 0
    num_inliers: int = 0
    extractor_name: str = ""
    matcher_name: str = ""
    device: str = "cpu"
    notes: str = ""


class BaseExtractor(ABC):
    """Abstract base class for image feature extractors."""

    name: str = ""
    category: str = "Classical"  # "Classical" | "Deep Learning" | "Line"
    descriptor_type: str = "none"
    description: str = ""

    @abstractmethod
    def extract(self, image_rgb: np.ndarray, max_keypoints: int = 1000) -> FeatureResult:
        """Extract features from an RGB uint8 image."""
        raise NotImplementedError


class BaseMatcher(ABC):
    """Abstract base class for feature matchers."""

    name: str = ""
    category: str = "Classical"  # "Classical" | "Deep Learning" | "Optical Flow" | "End-to-End"
    supported_descriptor_types: Tuple[str, ...] = ()
    is_end_to_end: bool = False  # True for detector-free matchers like LoFTR
    requires_images: bool = False  # True for LK optical flow or end-to-end matchers
    description: str = ""

    @abstractmethod
    def match(
        self,
        feat1: Optional[FeatureResult],
        feat2: Optional[FeatureResult],
        img1_rgb: Optional[np.ndarray] = None,
        img2_rgb: Optional[np.ndarray] = None,
    ) -> MatchResult:
        """Match features between image 1 and image 2."""
        raise NotImplementedError
