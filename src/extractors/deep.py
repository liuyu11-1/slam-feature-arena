"""Deep-learning local feature extractors (SuperPoint, ALIKED, DISK, XFeat)."""

from __future__ import annotations

import numpy as np

from src.core.base import BaseExtractor, FeatureResult
from src.core.registry import REGISTRY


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
            self._model = cls(max_num_keypoints=max_keypoints).eval().to(device)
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


def grid_indices(
    keypoints: np.ndarray, scores: np.ndarray, image_size: tuple[int, int], max_keypoints: int
) -> np.ndarray:
    """Select one point per occupied cell per round, breaking ties by confidence."""
    if len(keypoints) <= max_keypoints:
        return np.arange(len(keypoints))
    xy = np.clip((keypoints * 8 / image_size).astype(np.int32), 0, 7)
    cells = xy[:, 1] * 8 + xy[:, 0]
    order = np.lexsort((-scores, cells))
    # Each point's round is its zero-based rank within the sorted cell.
    starts = np.r_[True, np.diff(cells[order]) != 0]
    positions = np.arange(len(order))
    rounds = np.empty_like(order)
    rounds[order] = positions - np.maximum.accumulate(positions * starts)
    return np.lexsort((-scores, rounds))[:max_keypoints]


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
