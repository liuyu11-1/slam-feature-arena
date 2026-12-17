"""No model weights or NPU required."""
import unittest

import numpy as np
from deploy.atlas.run_dense import decode, match_descriptors, preprocess, size_stride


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

    def test_grid_and_native_rectangles(self):
        self.assertEqual(360 % size_stride("superpoint"), 0)
        self.assertEqual(352 % size_stride("xfeat"), 0)
        with self.assertRaises(ValueError):
            size_stride("unknown")
        logits = np.full((1, 65, 45, 80), -25.0, np.float32)
        logits[:, 64] = 0
        logits[0, 0, 3, 3] = 4
        logits[0, 0, 4, 5] = 3
        logits[0, 0, 34, 60] = -9
        classic = decode([logits], "superpoint", 2, False)
        grid = decode([logits], "superpoint", 2, False, grid=True)
        np.testing.assert_array_equal(classic[0], [[24,24],[40,32]])
        np.testing.assert_array_equal(grid[0], [[24,24],[480,272]])
        self.assertIsNone(grid[2])
        self.assertLess(grid[1][-1], .0005)
        self.assertGreater(grid[1][-1], .00001)

    def test_auto_grid_keeps_regular_points_and_can_switch(self):
        from src.grid_selection import needs_grid
        pts = np.array([[x*80+10+i*10, y*45+8] for x in range(8) for y in range(8) for i in range(7)])
        self.assertFalse(needs_grid(pts, (640,360), 500))
        self.assertTrue(needs_grid(pts[:399], (640,360), 500))
        upper = pts.copy()
        upper[:,1] %= 180
        self.assertTrue(needs_grid(upper, (640,360), 500))
        self.assertTrue(needs_grid(np.tile([[8,280]], (500,1)), (640,360), 500))
        logits = np.full((1,65,45,80), -25., dtype=np.float32)
        logits[:,64] = 0
        logits[0,0,4,5] = 3
        logits[0,0,34,60] = -9
        auto = decode([logits], "superpoint", 500, False, auto_grid=True)
        grid = decode([logits], "superpoint", 500, False, grid=True)
        np.testing.assert_array_equal(auto[0], grid[0])
        with self.assertRaises(ValueError):
            decode([logits], "xfeat", 500, False, auto_grid=True)
