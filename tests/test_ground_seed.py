import unittest

import numpy as np

from lidar_preprocess import make_preview


class GroundSeedTests(unittest.TestCase):
    def test_minimum_seed_preserves_low_ground_without_changing_default_preview(self):
        x, y = np.meshgrid(np.arange(8.), np.arange(8.))
        points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        points = np.vstack((points, [3, 3, 4]))
        low = make_preview(points, 8, 1, cell_min=True)
        default = make_preview(points, 8, 1)
        self.assertAlmostEqual(low.z[3, 3], 0)
        self.assertAlmostEqual(default.z[3, 3], 4)


if __name__ == '__main__':
    unittest.main()
