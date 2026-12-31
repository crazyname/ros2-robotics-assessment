"""Synthetic geometry controls for the first-rack low-ray supplement."""
from base64 import b64encode
from types import SimpleNamespace as NS
import unittest

import numpy as np

from m1_neighbor_support import supplement_native_ranges
from m1_rack_cloud import RackCloud
from m1_rack_rays import PIXEL
from m1_wall_fit_advisory import (
    NativeWallRow, OriginalPose, WallFitRejected, qualify_native_wall_row,
)


class NeighborSupportTest(unittest.TestCase):
    pose = (.10, 0., 0.)
    angles = np.linspace(-np.pi, np.pi, 360)

    def ray(self, ring, cols, ranges):
        self.xyz[0, ring, cols] = ranges * np.cos(self.angles[cols])
        self.xyz[1, ring, cols] = ranges * np.sin(self.angles[cols])
        self.xyz[2, ring, cols] = ranges * np.tan(-.35 + .95 * ring / 15)
        if ring == 6:
            self.high[cols] = ranges

    def setUp(self):
        self.xyz = np.full((3, 16, 360), np.nan)
        self.high = np.full(360, np.inf, dtype='<f4')
        sides = np.flatnonzero((abs(self.angles) > .7) & (abs(self.angles) < 1.35))
        self.ray(6, sides, 2. / abs(np.sin(self.angles[sides])))
        self.far = (6. - (self.pose[0] - .06)) / np.cos(self.angles)
        self.ray(6, slice(166, 172), self.far[166:172])  # six high anchors
        self.ray(5, slice(179, 183), self.far[179:183])
        self.ray(4, slice(179, 183), 2.2)  # nearer cargo on steeper beams
        self.ray(5, 174, self.far[174])   # isolated ray

    def supplement(self, other=None):
        return supplement_native_ranges(*self.xyz, self.high, self.pose, other or self.pose)

    def qualify(self, ranges):
        row = NativeWallRow(1, 1, 'lidar_link', 2 * np.pi / 359,
                            b64encode(ranges).decode('ascii'))
        prior = OriginalPose(1, 1, self.pose)
        return qualify_native_wall_row(row, prior, prior, asof_sim_ns=1, asof_ingress_ns=1)

    def test_adjacent_measurements_restore_wall_support(self):
        expected = self.high.copy()
        expected[179:183] = self.far[179:183]
        result = self.supplement()
        np.testing.assert_array_equal(result, expected)
        with self.assertRaisesRegex(WallFitRejected, 'insufficient_orthogonal_wall_returns'):
            self.qualify(self.high)
        np.testing.assert_allclose(self.qualify(result).map_xyyaw, self.pose, atol=1e-6)

    def test_no_high_plane_no_extension(self):
        self.xyz[:, 6, 166:172] = np.nan
        self.high[166:172] = np.inf
        np.testing.assert_array_equal(self.supplement(), self.high)

    def test_parallel_surface_and_single_ray_not_accepted(self):
        self.ray(5, slice(179, 182), self.far[179:182] - .020)
        np.testing.assert_array_equal(self.supplement(), self.high)

    def test_conflicting_priors_and_wrong_ring(self):
        with self.assertRaisesRegex(WallFitRejected, 'wall_priors_disagree'):
            self.supplement((.15, 0., 0.))
        self.xyz[2, 5, 179] += .02
        with self.assertRaisesRegex(WallFitRejected, 'unexpected_native_low_ray'):
            self.supplement()

    def pixel_cloud(self, x=.16):
        # Ranges are sampled along pixel centres but encoded at the reported
        # angles. Simulate a nearer cargo return on a separate, steeper beam.
        u, v = PIXEL
        cols = np.flatnonzero((abs(self.angles) > .7) & (abs(self.angles) < 1.35))
        self.ray(6, cols, 2. / abs(v[cols-1]))
        for ring, cols in ((6, np.arange(166, 172)), (5, np.arange(179, 183))):
            self.ray(ring, cols, (6.06-x)/u[cols-1])
        data = np.zeros((16, 360), dtype=[('xyz', '<f4', 3), ('ring', '<u2')])
        data['xyz'] = np.moveaxis(self.xyz, 0, -1)
        data['ring'] = np.arange(16)[:, None]
        fields = [NS(name=n, offset=i*4, datatype=7, count=1) for i, n in enumerate('xyz')]
        fields.append(NS(name='ring', offset=12, datatype=4, count=1))
        return NS(header=NS(frame_id='lidar_link', stamp=NS(sec=1, nanosec=0)),
                  height=16, width=360, point_step=14, row_step=14*360,
                  is_bigendian=False, fields=fields, data=bytearray(data.tobytes()))

    def test_pixel_fit_and_original_time_limits(self):
        frame = RackCloud.from_message(self.pixel_cloud(), 10)
        prior = OriginalPose(10**9, 15, (.16, 0., 0.))
        fix = frame.propose(prior, prior, asof_sim_ns=10**9, asof_ingress_ns=20)
        np.testing.assert_allclose(fix.map_xyyaw, prior.map_xyyaw, atol=1e-6)
        self.assertTrue(np.isposinf(frame.high[179:183]).all())
        for wheel, sim, ingress in [(OriginalPose(998_000_000, 15, self.pose), 10**9, 20),
                                    (prior, 1_120_000_000, 20), (prior, 10**9, 120_000_010)]:
            with self.assertRaisesRegex(WallFitRejected, 'unjoined_or_stale'):
                frame.propose(wheel, prior, asof_sim_ns=sim, asof_ingress_ns=ingress)

    def test_pixel_ray_must_also_clear_low_obstacles(self):
        # At x=.10 the nominal beam clears .26 m, but the pixel-centre beam
        # crosses x=3.65 at .25898 m. Reject the four tempting lower returns.
        frame = RackCloud.from_message(self.pixel_cloud(x=.10), 10)
        prior = OriginalPose(10**9, 15, self.pose)
        with self.assertRaisesRegex(WallFitRejected, 'insufficient_orthogonal_wall_returns'):
            frame.propose(prior, prior, asof_sim_ns=10**9, asof_ingress_ns=20)

    def test_reject_reordered_ring(self):
        cloud = self.pixel_cloud()
        cloud.data[12] = 1
        with self.assertRaisesRegex(WallFitRejected, 'unexpected_ring_order'):
            RackCloud.from_message(cloud, 10)


if __name__ == '__main__':
    unittest.main()
