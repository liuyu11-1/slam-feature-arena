"""Check the selection policy and tensor alignment without downloading weights."""
from unittest.mock import patch

import numpy as np
import pytest
import torch

from src.core import FeatureResult, REGISTRY
from src.extractors.deep import SuperPointExtractor
from src.grid_selection import quota_indices, superpoint_pool_size


def test_quota_then_fill():
    # Six high-confidence points are in one cell. The lower-scored tile gets a slot.
    xy = np.array([[0,0],[1,1],[2,1],[3,2],[4,3],[5,4],[40,26]], dtype=np.float32)
    scores = np.array([.9,.8,.7,.6,.5,.4,.1])
    np.testing.assert_array_equal(quota_indices(xy, scores, (80,40), 4), [0,1,2,6])
    np.testing.assert_array_equal(quota_indices(xy, scores, (80,40), 1), [0])
    assert quota_indices(xy[:0], scores[:0], (80,40), 1).size == 0
    assert superpoint_pool_size(500) == 3072
    with pytest.raises(ValueError):
        superpoint_pool_size(0)


def test_seven_slots_for_each_tile_and_global_fill():
    xy = np.array([[10*x+i, 10*y] for y in range(8) for x in range(8) for i in range(9)])
    scores = np.arange(len(xy), 0, -1)
    keep = quota_indices(xy, scores, (80,80), 500)
    assert len(np.unique(keep)) == 500
    counts = np.bincount(keep // 9, minlength=64)
    np.testing.assert_array_equal(counts[:26], 9)
    np.testing.assert_array_equal(counts[26:], 7)


def test_grid_lightglue_arrays_follow_kept_points():
    extractor = REGISTRY.get_extractor("SuperPoint (Grid)")
    assert {"LightGlue", "MNN + Ratio", "LK Optical Flow (KLT)"} <= set(
        REGISTRY.get_compatible_matchers(extractor.name))
    xy = np.array([[2,3],[3,4],[4,5],[75,75]], np.float32)
    scores = np.array([.1,.6,.8,.05], np.float32)
    desc = np.arange(4*256, dtype=np.float32).reshape(4,256)
    tensors = {"keypoints":torch.from_numpy(xy)[None],
               "descriptors":torch.from_numpy(desc)[None],
               "keypoint_scores":torch.from_numpy(scores)[None],
               "image_size":torch.tensor([[80.,80.]])}
    pool = FeatureResult(xy, desc, scores, image_size=(80,80), extra={"lg_feats":tensors})
    with patch.object(SuperPointExtractor, "extract", return_value=pool) as mock:
        out = extractor.extract(np.zeros((80,80,3), np.uint8), 2, native_resolution=True)
        assert mock.call_args.args[1] == 3072 and mock.call_args.kwargs["native_resolution"]
    np.testing.assert_array_equal(out.keypoints, xy[[2,3]])
    np.testing.assert_array_equal(out.descriptors, desc[[2,3]])
    for name, t in tensors.items():
        expected = t if name == "image_size" else t[:,[2,3]]
        assert torch.equal(out.extra["lg_feats"][name], expected)


def test_adaptive_retains_original_scores_when_coverage_is_sufficient():
    extractor = REGISTRY.get_extractor("SuperPoint (Adaptive)")
    xy = np.array([[x*80+10+i*9, y*45+16] for x in range(8) for y in range(8) for i in range(8)], np.float32)
    desc = np.zeros((len(xy), 256), np.float32)
    for n, expected in ((465, False), (300, True)):
        scores = np.full(len(xy), .0003, np.float32)
        scores[:n] = .001
        tensors = {"keypoints":torch.from_numpy(xy)[None],
                   "descriptors":torch.from_numpy(desc)[None],
                   "keypoint_scores":torch.from_numpy(scores)[None],
                   "image_size":torch.tensor([[640.,360.]])}
        pool = FeatureResult(xy, desc, scores, image_size=(640,360), extra={"lg_feats":tensors})
        with patch.object(SuperPointExtractor, "extract", return_value=pool):
            feat = extractor.extract(np.zeros((360,640,3), np.uint8), 500, native_resolution=True)
        assert feat.extra["grid_used"] == expected
        assert len(feat.keypoints) == (500 if expected else n)
        assert feat.extra["lg_feats"]["keypoints"].shape[1] == len(feat.keypoints)
