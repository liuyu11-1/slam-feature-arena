"""Offline regression checks for feature sampling and matching, without model downloads."""

from unittest.mock import Mock, patch

import numpy as np

from src.core import REGISTRY, FeatureResult
from src.extractors.deep import grid_indices


def _features(values, binary=False):
    return FeatureResult(
        keypoints=np.arange(2 * len(values), dtype=np.float32).reshape(-1, 2),
        descriptors=np.asarray(values, dtype=np.uint8 if binary else np.float32).reshape(-1, 1),
        descriptor_type="binary" if binary else "xfeat",
    )


def test_mnn_rejects_collisions_and_ambiguous_matches():
    source = _features([0, 0.1, 10, 25])
    target = _features([0, 10, 20, 29])
    matcher = REGISTRY.get_matcher("MNN + Ratio")
    result = matcher.match(source, target)
    # 0.1 is also close to 0, but fails the reverse check. 25 has ratio 4/5.
    np.testing.assert_array_equal(result.matches, [[0, 0], [2, 1]])
    np.testing.assert_array_equal(result.matched_kpts1, source.keypoints[[0, 2]])
    np.testing.assert_array_equal(result.matched_kpts2, target.keypoints[[0, 1]])
    assert matcher.match(_features([]), target).matches.shape == (0, 2)
    assert matcher.match(source, _features([0])).num_matches == 0
    assert matcher.match(_features([0]), _features([0, 0])).num_matches == 0


def test_mnn_binary_uses_hamming():
    # 128 differs from 0 by one bit, 127 by seven bits.
    match = REGISTRY.get_matcher("MNN + Ratio").match(_features([0], True), _features([127, 128], True))
    np.testing.assert_array_equal(match.matches, [[0, 1]])


def test_compatibility_and_bf_alias():
    legacy, current = "BF-L2 / MNN (Ratio Test)", "BF-L2 (Ratio Test)"
    assert legacy not in REGISTRY.list_matchers()
    assert current in REGISTRY.get_compatible_matchers("XFeat (Grid)")
    assert REGISTRY.check_compatibility("XFeat", legacy)[0]
    assert REGISTRY.get_matcher(legacy) is REGISTRY.get_matcher(current)
    assert REGISTRY.check_compatibility("XFeat (Grid)", "MNN + Ratio")[0]
    assert not REGISTRY.check_compatibility("GFTT (Shi-Tomasi)", "MNN + Ratio")[0]


def test_grid_preserves_correspondence():
    import torch

    xy = np.array([[6, 4], [2, 3], [3, 1], [25, 31], [79, 76]], np.float32)
    scores = np.array([0.7, 1.0, 0.9, 0.5, 0.15], np.float32)
    desc = np.arange(5 * 64, dtype=np.float32).reshape(5, 64)
    raw = {"keypoints": torch.from_numpy(xy), "scores": torch.from_numpy(scores),
           "descriptors": torch.from_numpy(desc)}
    candidate = FeatureResult(xy, desc, scores, image_size=(80, 80), extra={"xfeat_out": raw})
    image = np.zeros((80, 80, 3), np.uint8)
    with patch.object(REGISTRY.get_extractor("XFeat"), "extract", return_value=candidate) as extract:
        result = REGISTRY.get_extractor("XFeat (Grid)").extract(image, max_keypoints=4)
        extract.assert_called_once_with(image, max_keypoints=16)
    keep = [1, 3, 4, 2]  # One per occupied cell, then the runner-up in the first cell.
    np.testing.assert_array_equal(result.extra["candidate_indices"], keep)
    for name, tensor in raw.items():
        np.testing.assert_array_equal(getattr(result, name), tensor[keep].numpy())
        assert torch.equal(result.extra["xfeat_out"][name], tensor[keep])
    assert grid_indices(xy[:0], scores[:0], (80, 80), 4).size == 0
    np.testing.assert_array_equal(grid_indices(xy, scores, (80, 80), 8), np.arange(5))


def test_lightglue_resize_opt_out():
    import torch

    image = np.zeros((64, 96, 3), np.uint8)
    model = Mock()
    model.extract.return_value = {"keypoints": torch.empty(1, 0, 2), "descriptors": torch.empty(1, 0, 64)}
    extractor = REGISTRY.get_extractor("SuperPoint")
    with patch.object(extractor, "_ensure_model", return_value=(model, "cpu")):
        extractor.extract(image)
        assert model.extract.call_args.kwargs == {}
        extractor.extract(image, native_resolution=True)
        assert model.extract.call_args.kwargs == {"resize": None}
