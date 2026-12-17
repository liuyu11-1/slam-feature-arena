"""Small analytic checks, no LuSNAR download required."""

import unittest

import numpy as np

from benchmarks.lusnar_geometry import BASELINE, F, Pair, _depth, _relative_pose, _right_zbuffer


class LuSNARGeometryTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.zeros((512, 512), dtype=np.uint8)
        self.depth = np.full((1024, 1024), 2, dtype=np.float32)

    def pair(self, z2, transform=None):
        return Pair(self.gray, self.gray, 1, 2, self.depth, z2, transform)

    def test_stereo_disparity_and_unscorable_points(self):
        pair = self.pair(self.depth)
        points = np.array([[256, 256], [1, 50], [512, 0], [np.nan, 42]])
        projected = pair.project(points)
        np.testing.assert_allclose(projected[0], [256 - F * BASELINE / 4, 256])
        self.assertTrue(np.isnan(projected[1:]).all())
        np.testing.assert_allclose(pair.errors(points, projected + [3, 4])[0], 5)
        self.assertEqual(pair.project([]).shape, (0, 2))
        with self.assertRaises(ValueError):
            pair.errors([[0, 0]], [])

    def test_zbuffer_rejects_farther_points(self):
        # Two scene points with different depths project onto x=300.
        self.depth.fill(np.nan)
        self.depth[500, 400] = F * BASELINE / 100
        self.depth[500, 450] = F * BASELINE / 150
        pair = self.pair(_right_zbuffer(self.depth))
        projected = pair.project([[200, 250], [225, 250]])
        self.assertTrue(np.isnan(projected[0]).all())
        np.testing.assert_allclose(projected[1], [150, 250], atol=1e-4)

    def test_pfm_order_and_range(self):
        self.depth[0, 1] = 65504
        raw = b"Pf\n1024 1024\n-1\n" + self.depth.astype("<f4").tobytes()
        z = _depth(raw, 8)
        self.assertTrue(np.isnan(z[0, 1]))
        self.assertEqual(z[-1, 1], 2)
        distance = _depth(raw, 9)
        self.assertEqual(distance[512, 512], 2)
        self.assertAlmostEqual(float(distance[0, 512]), 2 / np.hypot(1, 512 / F), places=5)

    def test_pose_and_target_depth(self):
        # A rightward body translation corresponds to negative camera x.
        gt = b"#t,p,q\n1000,0,0,0,1,0,0,0\n5000,0,0.31,0,1,0,0,0\n"
        transform = _relative_pose(gt, 1001, 4999)
        expected = np.eye(4)
        expected[0, 3] = -0.31
        np.testing.assert_allclose(transform, expected, atol=1e-12)
        xy = np.array([[256, 256]])
        temporal = self.pair(self.depth, transform)
        np.testing.assert_allclose(temporal.project(xy), self.pair(self.depth).project(xy))
        self.assertTrue(np.isnan(self.pair(self.depth / 2, transform).project(xy)).all())
        with self.assertRaises(ValueError):
            _relative_pose(gt, 1, 10000)


if __name__ == "__main__":
    unittest.main()
