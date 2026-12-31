"""Synthetic full-room wall checks. No ROS, trajectory commands or Gazebo."""
from base64 import b64encode
from math import cos, dist, pi, sin
import os
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from m1_carry import PIVOT, RETURN_STAGE_X, plan_carry, plan_return
from m1_manipulation import ZONES
from m1_navigation import wrap
from m1_rack_cloud import RackCloud
from m1_rack_rays import STEP
from m1_transport_wall import _in_corridor, transport_wall
from m1_wall_fit_advisory import (NativeWallRow, OriginalPose, WallFitRejected,
                                  qualify_native_wall_row)
from m1_wall_visibility import WallVisibility
from p12_plan import SIM


def _samples(plan):
    for leg in plan.segments:
        a, b = leg.start, leg.end
        yield a
        if leg.kind == 'drive':
            yield ((a[0]+b[0])/2, (a[1]+b[1])/2, a[2])
        elif leg.kind == 'arc':
            angle = (leg.start_angle+leg.end_angle)/2
            h = wrap(angle+leg.direction*pi/2)
            x, y = leg.arc_point(angle)
            yield (x-PIVOT*cos(h), y-PIVOT*sin(h), h)
        else:
            # During rotation the front axle, not the origin, is stationary.
            h = wrap(a[2]+.5*wrap(b[2]-a[2]))
            yield (a[0]+PIVOT*(cos(a[2])-cos(h)), a[1]+PIVOT*(sin(a[2])-sin(h)), h)
    yield plan.goal


def _frame(scan):
    high = scan.astype('<f4')
    row = NativeWallRow(10**9, 10, 'lidar_link', STEP, b64encode(high).decode('ascii'))
    return RackCloud(row, None, high)


class TransportWallTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = yaml.safe_load((SIM / 'config/field.yaml').read_text(encoding='utf-8'))
        cls.visibility = WallVisibility(cls.cfg)
        cls.plan = plan_carry(cls.cfg, 'tool', (.855, .5, 0.), (0., 0., .007, 0.))
        cls.now = dict(asof_sim_ns=10**9, asof_ingress_ns=30)

    def test_loaded_and_stowed_routes(self):
        # Render nominal high walls, then remove an extra frontal sector on
        # loaded legs. This is a visibility stress case, not a measured load.
        for category, y in ZONES.items():
            for bay in self.cfg['storage_columns']:
                for plan in (plan_carry(self.cfg, category, (.855, bay, 0.), (0., 0., .007, 0.)),
                             plan_return(self.cfg, category, bay, (RETURN_STAGE_X, y, 0.),
                                         placed=(category,))):
                    poses = list(_samples(plan))
                    for pose, scan in zip(poses, self.visibility.predict_ranges(poses), strict=True):
                        x, y0, h = pose
                        if not plan.returning:
                            scan[163:197] = np.inf
                        wheel = OriginalPose(10**9, 11, (x-.010, y0+.007, wrap(h+.004)))
                        amcl = OriginalPose(10**9, 12, (x+.006, y0-.004, wrap(h-.006)))
                        frame = _frame(scan)
                        fix = transport_wall(frame, wheel, amcl, plan, **self.now)
                        self.assertLess(dist(fix.map_xyyaw[:2], pose[:2]), .008)
                        self.assertLessEqual(abs(fix.map_xyyaw[2]), pi)
                        self.assertLess(abs(wrap(fix.map_xyyaw[2]-h)), .012)
                        np.testing.assert_array_equal(frame.high, scan.astype('<f4'))

    def test_transport_is_scoped_and_never_substitutes_the_plan(self):
        gate = (3.6, 0., 0.)
        prior = OriginalPose(10**9, 11, gate)
        scan, = self.visibility.predict_ranges([gate])
        frame = _frame(scan)
        with self.assertRaisesRegex(WallFitRejected, 'first_rack_scope'):
            qualify_native_wall_row(frame.row, prior, prior, pixel_angles=True, **self.now)
        with self.assertRaisesRegex(WallFitRejected, 'missing_qualified'):
            transport_wall(frame, prior, prior, None, **self.now)
        with self.assertRaisesRegex(WallFitRejected, 'unjoined_or_stale'):
            transport_wall(frame, prior, prior, self.plan, asof_sim_ns=1_120_000_000,
                           asof_ingress_ns=30)
        with self.assertRaisesRegex(WallFitRejected, 'insufficient_orthogonal'):
            transport_wall(_frame(np.full(360, np.inf)), prior, prior, self.plan, **self.now)
        other = OriginalPose(10**9, 11, (3.6, .10, 0.))
        with self.assertRaisesRegex(WallFitRejected, 'priors_disagree'):
            transport_wall(frame, prior, other, self.plan, **self.now)
        outside, = self.visibility.predict_ranges([other.map_xyyaw])
        with self.assertRaisesRegex(WallFitRejected, 'off_route'):
            transport_wall(_frame(outside), other, other, self.plan, **self.now)

    @patch.dict(os.environ, M1_SPEED_PROFILE='p2')
    def test_return_arc_chord_is_not_in_the_wall_corridor(self):
        plan = plan_return(self.cfg, 'tool', .5, (RETURN_STAGE_X, .45, 0.), placed=('tool',))
        arc = next(s for s in plan.segments if s.kind == 'arc')
        h = wrap(arc.start[2]+wrap(arc.end[2]-arc.start[2])/2)
        a, b = arc.arc_point(arc.start_angle), arc.arc_point(arc.end_angle)
        chord = ((a[0]+b[0])/2-PIVOT*cos(h), (a[1]+b[1])/2-PIVOT*sin(h), h)
        self.assertFalse(_in_corridor(plan, chord, .015))
        x, y = arc.arc_point((arc.start_angle+arc.end_angle)/2)
        self.assertTrue(_in_corridor(plan, (x-PIVOT*cos(h), y-PIVOT*sin(h), h), .015))


if __name__ == '__main__':
    unittest.main()
