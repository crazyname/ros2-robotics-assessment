"""Small regression checks against native first-rack measurements, without ROS."""
import unittest

import numpy as np
import yaml

from m1_wall_visibility import WallVisibility
from p12_plan import SIM


class WallVisibilityTest(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((SIM / 'config/field.yaml').read_text(encoding='utf-8'))
        self.model = WallVisibility(self.cfg)

    def test_stock_bend(self):
        # Rounded wheel-odom map poses at 29, 31 and 33 s, run 50255587647.
        poses = [(.08118, .03478, -.18233), (.10421, .04937, -.28904),
                 (.12798, .05976, -.38505)]
        before, weak, after = self.model.counts(poses)
        self.assertGreaterEqual(min(*before, *after), 8)
        self.assertLess(weak[0], 8)
        self.assertGreater(weak[1], 90)

        # Measured high-wall row, including self-occlusion and the far edge
        # at column 210 missed by the upward beam in the bend.
        ranges = self.model.predict_ranges(poses)
        self.assertEqual(ranges.shape, (3, 360))
        np.testing.assert_allclose(ranges[1, [100, 173, 182, 238]],
                                   [.56867, 5.23535, 6.14312, 2.86714], atol=.002)
        self.assertTrue(np.isposinf(ranges[1, [0, 184, 199, 210, 359]]).all())
        self.assertTrue(np.isfinite(ranges[0, 210]))

    def test_unsupported_inputs(self):
        with self.assertRaises(ValueError):
            WallVisibility(dict(self.cfg, box_size=.35))
        with self.assertRaises(ValueError):
            self.model.counts([[0., np.nan, 0.]])


if __name__ == '__main__':
    unittest.main()
