"""Deep-learning local feature extractors (SuperPoint, ALIKED, DISK, XFeat)."""

from __future__ import annotations

import numpy as np

from src.core.base import BaseExtractor, FeatureResult
from src.core.registry import REGISTRY
from src.grid_selection import SP_GRID_THRESHOLD, grid_indices, needs_grid, quota_indices, superpoint_pool_size


def _get_torch_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _rgb_to_tensor(image_rgb: np.ndarray, device):
    import torch

    tensor = torch.from_numpy(image_rgb).float() / 255.0
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(device)
    return tensor


class _LightGlueExtractorBase(BaseExtractor):
    """Base wrapper for extractors provided by the `lightglue` package."""

    category = "Deep Learning"
    _lg_cls_name: str = ""
    _model_args = {}

    def __init__(self) -> None:
        self._model = None
        self._max_kpts_cached: int = -1

    def _ensure_model(self, max_keypoints: int):
        try:
            import lightglue
        except ImportError as exc:
            raise ImportError(
                "未安装 `lightglue` 包。请运行: "
                "`pip install git+https://github.com/cvg/LightGlue.git`"
            ) from exc

        device = _get_torch_device()
        if self._model is None or self._max_kpts_cached != max_keypoints:
            cls = getattr(lightglue, self._lg_cls_name)
            self._model = cls(max_num_keypoints=max_keypoints, **self._model_args).eval().to(device)
            self._max_kpts_cached = max_keypoints
        return self._model, device

    def extract(
        self, image_rgb: np.ndarray, max_keypoints: int = 1000, *, native_resolution: bool = False
    ) -> FeatureResult:
        """Set native_resolution to bypass LightGlue's default input resizing."""
        import torch

        model, device = self._ensure_model(max_keypoints)
        img_t = _rgb_to_tensor(image_rgb, device)
        with torch.inference_mode():
            feats = model.extract(img_t, resize=None) if native_resolution else model.extract(img_t)

        kpts = feats["keypoints"][0].detach().cpu().numpy().astype(np.float32)
        descs = feats["descriptors"][0].detach().cpu().numpy().astype(np.float32)
        scores = (
            feats["keypoint_scores"][0].detach().cpu().numpy().astype(np.float32)
            if "keypoint_scores" in feats
            else np.ones((len(kpts),), dtype=np.float32)
        )
        return FeatureResult(
            keypoints=kpts,
            descriptors=descs,
            scores=scores,
            descriptor_type=self.descriptor_type,
            image_size=(image_rgb.shape[1], image_rgb.shape[0]),
            extra={"lg_feats": feats},
        )


@REGISTRY.register_extractor
class SuperPointExtractor(_LightGlueExtractorBase):
    name = "SuperPoint"
    descriptor_type = "superpoint"
    _lg_cls_name = "SuperPoint"
    description = "自监督深度学习关键点检测与描述子，抗光照与弱纹理能力强，经典搭配 LightGlue。"


@REGISTRY.register_extractor
class SuperPointGridExtractor(SuperPointExtractor):
    name = "SuperPoint (Grid)"
    description = "放宽 SuperPoint 候选阈值，在 8×8 区域内优先保留高分点，剩余名额按全局分数补齐。"
    _model_args = {"detection_threshold": SP_GRID_THRESHOLD}
    adaptive = False

    def extract(self, image_rgb, max_keypoints=1000, *, native_resolution=False):
        import torch

        pool = super().extract(image_rgb, superpoint_pool_size(max_keypoints),
                               native_resolution=native_resolution)
        grid = True
        if self.adaptive:
            keep = np.flatnonzero(pool.scores > .0005)
            if len(keep) > max_keypoints:
                keep = keep[np.argsort(-pool.scores[keep], kind="stable")[:max_keypoints]]
            grid = needs_grid(pool.keypoints[keep], pool.image_size, max_keypoints)
        if grid:
            keep = quota_indices(pool.keypoints, pool.scores, pool.image_size, max_keypoints)
        feats = pool.extra["lg_feats"]
        idx = torch.as_tensor(keep, dtype=torch.long, device=feats["keypoints"].device)
        selected = {
            key: val.index_select(1, idx) if key in ("keypoints", "keypoint_scores", "descriptors") else val
            for key, val in feats.items()
        }
        return FeatureResult(
            keypoints=pool.keypoints[keep], descriptors=pool.descriptors[keep], scores=pool.scores[keep],
            descriptor_type=self.descriptor_type, image_size=pool.image_size,
            extra={"lg_feats": selected, "candidate_indices": keep, "grid_used": grid},
        )


@REGISTRY.register_extractor
class SuperPointAdaptiveExtractor(SuperPointGridExtractor):
    name = "SuperPoint (Adaptive)"
    description = "前视相机的地面主要在下半幅时，按默认点数、下半幅点数和格子覆盖决定是否分区。"
    adaptive = True


@REGISTRY.register_extractor
class ALIKEDExtractor(_LightGlueExtractorBase):
    name = "ALIKED"
    descriptor_type = "aliked"
    _lg_cls_name = "ALIKED"
    description = "轻量高效的可变形局部特征提取器，视角与光照变化下重复率高，支持 LightGlue。"


@REGISTRY.register_extractor
class DISKExtractor(_LightGlueExtractorBase):
    name = "DISK"
    descriptor_type = "disk"
    _lg_cls_name = "DISK"
    description = "基于强化学习训练的高精度局部特征提取器，支持 LightGlue 与 BF-L2。"


@REGISTRY.register_extractor
class XFeatExtractor(BaseExtractor):
    name = "XFeat"
    category = "Deep Learning"
    descriptor_type = "xfeat"
    description = "CVPR 2024 极速轻量级深度特征（Accelerated Features），CPU/端侧亦可实时运行。"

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
                trust_repo=True,
            )
            self._model = self._model.to(device).eval()
        return self._model, device

    def extract(self, image_rgb: np.ndarray, max_keypoints: int = 1000) -> FeatureResult:
        import torch

        model, device = self._ensure_model()
        img_t = _rgb_to_tensor(image_rgb, device)
        with torch.inference_mode():
            out = model.detectAndCompute(img_t, top_k=max_keypoints)[0]

        kpts = out["keypoints"].detach().cpu().numpy().astype(np.float32)
        descs = out["descriptors"].detach().cpu().numpy().astype(np.float32)
        scores = out["scores"].detach().cpu().numpy().astype(np.float32)
        return FeatureResult(
            keypoints=kpts,
            descriptors=descs,
            scores=scores,
            descriptor_type=self.descriptor_type,
            image_size=(image_rgb.shape[1], image_rgb.shape[0]),
            extra={"xfeat_out": out},
        )


@REGISTRY.register_extractor
class XFeatGridExtractor(XFeatExtractor):
    name = "XFeat (Grid)"
    description = "从最多 4 倍预算的 XFeat 候选点中，按 8×8 网格逐轮选取高分点，减少特征聚集。"

    def extract(self, image_rgb: np.ndarray, max_keypoints: int = 1000) -> FeatureResult:
        import torch

        # Reuse the regular extractor's weights and retain the original candidate indices.
        pool = REGISTRY.get_extractor("XFeat").extract(image_rgb, max_keypoints=4 * max_keypoints)
        keep = grid_indices(pool.keypoints, pool.scores, pool.image_size, max_keypoints)
        raw = pool.extra["xfeat_out"]
        idx = torch.as_tensor(keep, dtype=torch.long, device=raw["keypoints"].device)
        selected = {key: value.index_select(0, idx) for key, value in raw.items()}
        return FeatureResult(
            keypoints=pool.keypoints[keep],
            descriptors=pool.descriptors[keep],
            scores=pool.scores[keep],
            descriptor_type=self.descriptor_type,
            image_size=pool.image_size,
            extra={"xfeat_out": selected, "candidate_indices": keep},
        )


@REGISTRY.register_extractor
class RaCoExtractor(BaseExtractor):
    name = "RaCo"
    category = "Deep Learning"
    descriptor_type = "aliked"
    description = (
        "ETH CVG 开源 RaCo 关键点检测与排序器（搭配 ALIKED 密集描述子采样），"
        "原生支持 RaCo + LightGlue、RaCo + LK 及 MNN/BF-L2。"
    )

    def __init__(self) -> None:
        self._raco = None
        self._aliked = None

    def _ensure_models(self):
        import torch

        try:
            import lightglue
        except ImportError as exc:
            raise ImportError(
                "RaCo 描述子采样需要安装 `lightglue` 包。请运行: "
                "`pip install git+https://github.com/cvg/LightGlue.git`"
            ) from exc

        device = _get_torch_device()
        if self._raco is None:
            self._raco = torch.hub.load(
                "cvg/RaCo",
                "raco",
                pretrained=True,
                trust_repo=True,
            ).eval().to(device)
        if self._aliked is None:
            self._aliked = lightglue.ALIKED(max_num_keypoints=1024).eval().to(device)
        return self._raco, self._aliked, device

    def extract(self, image_rgb: np.ndarray, max_keypoints: int = 1000) -> FeatureResult:
        import torch

        raco_model, aliked_model, device = self._ensure_models()
        img_t = _rgb_to_tensor(image_rgb, device)
        h, w = image_rgb.shape[:2]

        with torch.inference_mode():
            raco_out = raco_model.extract(img_t)
            kpts_px = raco_out["keypoints"]  # (1, N, 2)
            scores = raco_out.get("ranker_scores", raco_out["keypoint_scores"])  # (1, N)

            # RaCo outputs ranked keypoints; enforce max_keypoints budget by score
            n_avail = kpts_px.shape[1]
            if n_avail > max_keypoints:
                topk_idx = torch.topk(scores[0], k=max_keypoints, sorted=True).indices
                kpts_px = kpts_px[:, topk_idx, :]
                scores = scores[:, topk_idx]

            # Sample ALIKED dense descriptors at RaCo keypoint coordinates
            wh = torch.tensor([w - 1, h - 1], device=device, dtype=kpts_px.dtype)
            kpts_norm = 2.0 * (kpts_px - aliked_model.coords_offset) / wh - 1.0
            feature_map, _ = aliked_model.extract_dense_map(img_t)
            desc_list, _ = aliked_model.desc_head(feature_map, [kpts_norm[0]])
            descs_t = torch.stack(desc_list)  # (1, K, 128)

            lg_feats = {
                "keypoints": kpts_px,
                "descriptors": descs_t,
                "keypoint_scores": scores,
                "image_size": torch.tensor([[w, h]], dtype=torch.float32, device=device),
            }

        kpts = kpts_px[0].detach().cpu().numpy().astype(np.float32)
        descs = descs_t[0].detach().cpu().numpy().astype(np.float32)
        sc = scores[0].detach().cpu().numpy().astype(np.float32)
        return FeatureResult(
            keypoints=kpts,
            descriptors=descs,
            scores=sc,
            descriptor_type=self.descriptor_type,
            image_size=(w, h),
            extra={"lg_feats": lg_feats},
        )
