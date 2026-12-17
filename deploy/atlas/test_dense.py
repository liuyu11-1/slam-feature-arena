"""No model weights or NPU required."""
import unittest

import numpy as np
from deploy.atlas.run_dense import decode, match_descriptors, preprocess


class DenseTests(unittest.TestCase):
    def test_detector_only(self):
        logits = np.full((1, 65, 4, 4), -20.0, np.float32)
        logits[:, 64] = 0
        logits[0, 8 * 2 + 3, 1, 2] = 20.0
        xy, scores, desc = decode([logits], "superpoint", descriptors=False)
        np.testing.assert_array_equal(xy, [[19, 10]])
        self.assertGreater(scores[0], .99)
        self.assertIsNone(desc)
        with self.assertRaises(ValueError):
            decode([logits], "superpoint")
        features = np.ones((1, 256, 4, 4), np.float32)
        full = decode([features, logits], "superpoint")
        np.testing.assert_array_equal(xy, full[0])
        np.testing.assert_allclose(np.linalg.norm(full[2], axis=1), [1.0])
        self.assertEqual(len(match_descriptors([full, full], True)[0]), 0)

    def test_constant_frame(self):
        gray = np.full((32, 32), 255, np.uint8)
        np.testing.assert_allclose(preprocess(gray, "xfeat"), 0)
        np.testing.assert_allclose(preprocess(gray, "superpoint"), 1)
