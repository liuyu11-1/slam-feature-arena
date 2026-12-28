"""Deep-learning feature matchers (LightGlue, LoFTR)."""

from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np

from src.core.base import BaseMatcher, FeatureResult, MatchResult
from src.core.registry import REGISTRY


def _get_torch_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _empty_match() -> MatchResult:
    return MatchResult(
        matches=np.zeros((0, 2), dtype=np.int32),
        matched_kpts1=np.zeros((0, 2), dtype=np.float32),
        matched_kpts2=np.zeros((0, 2), dtype=np.float32),
    )


@REGISTRY.register_matcher
class LightGlueMatcher(BaseMatcher):
    name = "LightGlue"
    category = "Deep Learning"
    supported_descriptor_types = ("superpoint", "aliked", "disk", "sift")
    description = "ETH CVG 开源的自适应剪枝深度匹配器，原生支持 SuperPoint / ALIKED / DISK / SIFT。"

    def __init__(self) -> None:
        self._models: Dict[str, object] = {}

    def _ensure_model(self, feature_type: str):
        try:
            from lightglue import LightGlue
        except ImportError as exc:
            raise ImportError(
                "未安装 `lightglue` 包。请运行: "
                "`pip install git+https://github.com/cvg/LightGlue.git`"
            ) from exc

        device = _get_torch_device()
        if feature_type not in self._models:
            self._models[feature_type] = LightGlue(features=feature_type).eval().to(device)
        return self._models[feature_type], device

    def _build_sift_dict(self, feat: FeatureResult, device):
        import torch

        w, h = feat.image_size
        kpts = torch.from_numpy(feat.keypoints).float().unsqueeze(0).to(device)
        descs = torch.from_numpy(feat.descriptors).float().unsqueeze(0).to(device)
        # Normalize SIFT descriptors (RootSIFT-like L2 norm expected by LightGlue)
        descs = descs / (descs.norm(dim=-1, keepdim=True) + 1e-6)
        scales = torch.from_numpy(feat.extra["scales"]).float().unsqueeze(0).to(device)
        oris = torch.from_numpy(feat.extra["oris"]).float().unsqueeze(0).to(device)
        oris = oris * (np.pi / 180.0)
        return {
            "keypoints": kpts,
            "descriptors": descs,
            "scales": scales,
            "oris": oris,
            "image_size": torch.tensor([[w, h]], dtype=torch.float32, device=device),
        }

    def match(
        self,
        feat1: Optional[FeatureResult],
        feat2: Optional[FeatureResult],
        img1_rgb: Optional[np.ndarray] = None,
        img2_rgb: Optional[np.ndarray] = None,
    ) -> MatchResult:
        import torch

        if feat1 is None or feat2 is None or feat1.num_features == 0 or feat2.num_features == 0:
            return _empty_match()

        feature_type = feat1.descriptor_type
        model, device = self._ensure_model(feature_type)

        if "lg_feats" in feat1.extra and "lg_feats" in feat2.extra:
            d0 = feat1.extra["lg_feats"]
            d1 = feat2.extra["lg_feats"]
        elif feature_type == "sift":
            d0 = self._build_sift_dict(feat1, device)
            d1 = self._build_sift_dict(feat2, device)
        else:
            raise ValueError(f"LightGlue 不支持特征类型: {feature_type}")

        with torch.inference_mode():
            out = model({"image0": d0, "image1": d1})

        matches01 = out["matches"][0].detach().cpu().numpy().astype(np.int32)
        if len(matches01) == 0:
            return _empty_match()

        scores = out["scores"][0].detach().cpu().numpy().astype(np.float32) if "scores" in out else None
        mk1 = feat1.keypoints[matches01[:, 0]]
        mk2 = feat2.keypoints[matches01[:, 1]]
        return MatchResult(
            matches=matches01,
            matched_kpts1=mk1,
            matched_kpts2=mk2,
            scores=scores,
        )


@REGISTRY.register_matcher
class LoFTRMatcher(BaseMatcher):
    name = "LoFTR (End-to-End)"
    category = "End-to-End"
    supported_descriptor_types = ()
    is_end_to_end = True
    requires_images = True
    description = "无检测器 Transformer 半稠密匹配器（Kornia 预训练权重），弱纹理与大视角场景极强。"

    def __init__(self) -> None:
        self._model = None

    def _ensure_model(self):
        try:
            from kornia.feature import LoFTR
        except ImportError as exc:
            raise ImportError("未安装 `kornia` 包。请运行: `pip install kornia`") from exc

        device = _get_torch_device()
        if self._model is None:
            self._model = LoFTR(pretrained="outdoor").eval().to(device)
        return self._model, device

    def match(
        self,
        feat1: Optional[FeatureResult],
        feat2: Optional[FeatureResult],
        img1_rgb: Optional[np.ndarray] = None,
        img2_rgb: Optional[np.ndarray] = None,
    ) -> MatchResult:
        import torch

        if img1_rgb is None or img2_rgb is None:
            return _empty_match()

        model, device = self._ensure_model()

        # Resize to multiples of 8 (cap max side at 840 for responsive CPU/GPU inference)
        def _prep(img: np.ndarray):
            h, w = img.shape[:2]
            max_side = 840
            scale = min(1.0, max_side / max(h, w))
            nw = max(16, (int(w * scale) // 8) * 8)
            nh = max(16, (int(h * scale) // 8) * 8)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
            t = torch.from_numpy(resized).float()[None, None] / 255.0
            return t.to(device), (w / nw, h / nh)

        t0, (sx0, sy0) = _prep(img1_rgb)
        t1, (sx1, sy1) = _prep(img2_rgb)

        with torch.inference_mode():
            out = model({"image0": t0, "image1": t1})

        mk0 = out["keypoints0"].detach().cpu().numpy().astype(np.float32)
        mk1 = out["keypoints1"].detach().cpu().numpy().astype(np.float32)
        conf = out["confidence"].detach().cpu().numpy().astype(np.float32)

        if len(mk0) == 0:
            return _empty_match()

        # Keep confident matches
        keep = conf >= 0.4
        mk0, mk1, conf = mk0[keep], mk1[keep], conf[keep]
        mk0[:, 0] *= sx0
        mk0[:, 1] *= sy0
        mk1[:, 0] *= sx1
        mk1[:, 1] *= sy1

        idx = np.arange(len(mk0), dtype=np.int32)
        matches = np.stack([idx, idx], axis=1)
        return MatchResult(
            matches=matches,
            matched_kpts1=mk0,
            matched_kpts2=mk1,
            scores=conf,
        )


@REGISTRY.register_matcher
class LighterGlueMatcher(BaseMatcher):
    name = "LighterGlue (XFeat)"
    category = "Deep Learning"
    supported_descriptor_types = ("xfeat",)
    description = "XFeat 官方配套的轻量级 LightGlue 匹配器，利用全局上下文信息增强 XFeat 匹配。"

    def __init__(self) -> None:
        self._model = None

    def _ensure_model(self):
        import torch

        device = _get_torch_device()
        if self._model is None:
            self._model = torch.hub.load(
                "verlab/accelerated_features",
                "XFeat",
                pretrained=True,
                top_k=4096,
            )
            self._model = self._model.to(device).eval()
        return self._model, device

    def match(
        self,
        feat1: Optional[FeatureResult],
        feat2: Optional[FeatureResult],
        img1_rgb: Optional[np.ndarray] = None,
        img2_rgb: Optional[np.ndarray] = None,
    ) -> MatchResult:
        import torch

        if (
            feat1 is None
            or feat2 is None
            or "xfeat_out" not in feat1.extra
            or "xfeat_out" not in feat2.extra
            or feat1.num_features == 0
            or feat2.num_features == 0
        ):
            return _empty_match()

        model, _ = self._ensure_model()
        d0 = dict(feat1.extra["xfeat_out"])
        d1 = dict(feat2.extra["xfeat_out"])
        d0["image_size"] = feat1.image_size
        d1["image_size"] = feat2.image_size

        with torch.inference_mode():
            mkpts0, mkpts1, idx_pairs = model.match_lighterglue(d0, d1)

        if mkpts0 is None or len(mkpts0) == 0:
            return _empty_match()

        mk0 = np.asarray(mkpts0, dtype=np.float32)
        mk1 = np.asarray(mkpts1, dtype=np.float32)
        if idx_pairs is not None and len(idx_pairs) == len(mk0):
            matches = np.asarray(idx_pairs, dtype=np.int32)
        else:
            # Fallback: map matched coordinates back to nearest extracted keypoint indices
            d_mat1 = np.linalg.norm(mk0[:, None, :] - feat1.keypoints[None, :, :], axis=-1)
            d_mat2 = np.linalg.norm(mk1[:, None, :] - feat2.keypoints[None, :, :], axis=-1)
            matches = np.stack([np.argmin(d_mat1, axis=1), np.argmin(d_mat2, axis=1)], axis=1).astype(np.int32)

        return MatchResult(
            matches=matches,
            matched_kpts1=mk0,
            matched_kpts2=mk1,
        )
