"""Stock manipulation geometry and safety edges, without ROS or Gazebo."""
from types import SimpleNamespace as NS
from time import monotonic_ns, time_ns
import unittest

import numpy as np

from m1_manipulation import (
    ARM, CONTACT, LIFT, MS, WHEELS, Manipulation, Station, attachment_at, box_bottom, fit_floor,
    observed_pick_slot, release_margin, tip,
)
from m1_manipulation_floor import carry_tilt, measure_floor
from m1_rack_rays import ELEVATION, NATIVE, PIXEL, SLOPE, STEP


PICK = Station(1, (.855, .5, 0.), -.004, (.445, 0., 0.))
PLACE = Station(1, (4.405, .45, 0.), -.004)


class GeometryTest(unittest.TestCase):
    def test_slot_depends_on_observations(self):
        for y in (1.5, .5, -.5, -1.5):
            sample = Station(1, (.858, y, 0.), -.004, (.442, 0., 0.))
            self.assertEqual(observed_pick_slot(sample), y)
        with self.assertRaisesRegex(ValueError, 'wrong_pick_observation'):
            observed_pick_slot(Station(1, (.855, .31, 0.), -.004, (.445, 0., 0.)))

    def test_measured_grip_and_release(self):
        xy = np.mgrid[.27:.63:7j, -.2:.2:7j].reshape(2, -1).T
        points = np.column_stack((xy, np.full(len(xy), -.004)))
        self.assertAlmostEqual(fit_floor(points), -.004)
        points[5, 2] += .01
        with self.assertRaisesRegex(ValueError, 'unverified_floor'):
            fit_floor(points)
        grip = attachment_at(PICK, CONTACT)
        self.assertAlmostEqual(grip[2], .011, places=5)
        self.assertAlmostEqual(tip(LIFT)[0][2]-tip(CONTACT)[0][2], .08, places=5)
        self.assertAlmostEqual(release_margin('tool', PLACE, grip, CONTACT, CONTACT), .05)

    def test_stock_floor_seal_and_full_lift(self):
        station = Station(1, PICK.base_xyyaw, 0., PICK.box_xyyaw)
        grip = attachment_at(station, CONTACT)
        self.assertAlmostEqual(grip[2], .007, places=5)
        self.assertLess(tip(CONTACT)[1][2, 0], -.98)
        for height in (-.007, .007):
            invalid = Station(1, PICK.base_xyyaw, height, PICK.box_xyyaw)
            with self.assertRaisesRegex(ValueError, 'outside_seal_window'):
                attachment_at(invalid, CONTACT)
        clearances = []
        for q in np.linspace(CONTACT, LIFT, 101):
            corners, _ = box_bottom(grip, CONTACT, q)
            clearances.append(min(corners[:, 2])-station.floor_z)
        self.assertAlmostEqual(clearances[0], 0.)
        self.assertTrue(np.all(np.diff(clearances) > 0.))
        self.assertAlmostEqual(clearances[-1], .08, places=5)
        self.assertGreater(release_margin('tool', Station(2, PLACE.base_xyyaw, 0.),
                                          grip, CONTACT, CONTACT), .01)

    def test_wrong_zone_unverified_height_or_tilt(self):
        grip = attachment_at(PICK, CONTACT)
        for label, station, q in (
            ('food', PLACE, CONTACT),
            ('tool', Station(2, (4.45, .45, 0.), -.004), CONTACT),
            ('tool', Station(2, PLACE.base_xyyaw, -.007), CONTACT),
            ('tool', PLACE, LIFT),
        ):
            with self.assertRaises(ValueError):
                release_margin(label, station, grip, CONTACT, q)
        with self.assertRaisesRegex(ValueError, 'outside_pick_window'):
            attachment_at(Station(1, PICK.base_xyyaw, -.004, (.46, 0., 0.)), CONTACT)


class FloorTest(unittest.TestCase):
    @staticmethod
    def frame(levels):
        xyz = np.full((16, 360, 3), np.inf)
        for i, level in enumerate(levels):
            d = (level-.40) * np.hypot(1., SLOPE[i]) / SLOPE[i]
            radius = d*np.cos(ELEVATION[i])
            xyz[i, 1:-1] = np.column_stack((radius*NATIVE[0], radius*NATIVE[1],
                                             d*np.sin(ELEVATION[i])))
        row = NS(stamp_ns=1, ingress_ns=1, frame_id='lidar_link', step_rad=STEP)
        return NS(xyz=xyz, row=row)

    def test_plane_from_measured_ranges(self):
        frame = self.frame((-.004, -.004))
        frame.xyz[:, 160:180] = np.nan  # partial occlusion
        floor = measure_floor(frame)
        self.assertAlmostEqual(floor.floor_z, -.004, places=6)
        self.assertEqual(floor.station(PICK.base_xyyaw, PICK.box_xyyaw).stamp_ns, 1)

    def test_transport_planes(self):
        frame = self.frame((0., 0.))
        frame.xyz[:, 150:205] = np.nan
        self.assertLess(carry_tilt(frame), 1.e-6)
        edge = .004*(abs(NATIVE[1]) < .035)
        self.assertLess(carry_tilt(self.frame((edge, edge))), 1.e-6)
        broad = .004*(abs(NATIVE[1]) < .20)
        with self.assertRaisesRegex(ValueError, 'carry_floor_mixed_surfaces'):
            carry_tilt(self.frame((broad, broad)))
        with self.assertRaisesRegex(ValueError, 'carry_floor_disagreement'):
            carry_tilt(self.frame((.001, -.002)))
        with self.assertRaisesRegex(ValueError, 'carry_floor_tilt'):
            carry_tilt(self.frame((.008*NATIVE[0], .008*NATIVE[0])))

    def test_two_surfaces_and_one_sided_patch_rejected(self):
        with self.assertRaisesRegex(ValueError, 'inconsistent_rings'):
            measure_floor(self.frame((-.004, -.006)))
        frame = self.frame((0., 0.))
        frame.xyz[:, :180] = np.nan
        with self.assertRaisesRegex(ValueError, 'not_surrounding_station'):
            measure_floor(frame)

    def test_carry_flat_floor_with_median_seed(self):
        levels = np.zeros(358)
        levels[264:274] = .001
        levels[65:76] = -.0014
        levels[202:218] = .001
        levels[301:306] = -.009
        self.assertLess(carry_tilt(self.frame((levels, levels))), .001)

    def test_carry_flat_floor_with_boundary_inlier_refit(self):
        levels = np.zeros(358)
        levels[100:110] = .00112
        levels[200:205] = .006
        frame = self.frame((levels, levels))
        self.assertLess(carry_tilt(frame), .001)
        with self.assertRaisesRegex(ValueError, 'unverified_floor_plane'):
            measure_floor(frame)

    def test_carry_rejects_floor_height_offset(self):
        # The visible side is within the raw height band, but the fitted
        # height at the base is 10.3 mm and must fail independently of slope.
        slope, offset = .002, .0103
        levels = []
        for ring in (0, 1):
            radius = (offset-.40-.06*slope) / (SLOPE[ring]-slope*PIXEL[0])
            levels.append(.40 + radius*SLOPE[ring])
        frame = self.frame(levels)
        frame.xyz[:, 1:-1][:, NATIVE[0] > 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'carry_floor_tilt'):
            carry_tilt(frame)


class EdgeTest(unittest.TestCase):
    def setUp(self):
        self.stops = []
        self.arm = Manipulation(None, self.stops.append, lambda *args, **kw: None)
        self.assertFalse(self.arm.ready())
        self.arm._now = lambda: 1234
        self.arm._healthy = lambda: True
        self.edge(False, time_ns()-2_000)
        self.arm.request_ns = time_ns()
        self.arm.stage = 'attaching'

    def edge(self, value, sent=None):
        self.arm._seal(NS(data=value), {'source_timestamp': sent or time_ns()})

    def test_old_true_cannot_authorize_lift(self):
        self.edge(True, self.arm.request_ns-1)
        self.assertEqual(self.arm.stage, 'fault')
        self.assertEqual(len(self.stops), 1)

    def test_loss_cannot_be_undone_by_reseal(self):
        self.edge(True)
        self.arm.stage = 'carrying'
        self.edge(False)
        self.edge(True)
        self.assertEqual(self.arm.stage, 'fault')
        self.assertIsNone(self.arm.release_ns)
        self.assertEqual(len(self.stops), 1)

    def test_service_success_alone_does_not_release(self):
        self.edge(True)
        arm = self.arm
        arm.stage, arm.baseline = 'releasing', arm.sequence
        arm.request_ns = time_ns()
        arm.deadline = monotonic_ns()+100*MS
        arm.response = NS(done=lambda: True, result=lambda: NS(success=True))
        self.assertEqual(arm.tick(), 'releasing')
        self.assertIsNone(arm.release_ns)
        self.edge(False)
        self.assertEqual(arm.release_ns, 1234)
        arm.deadline = 0
        self.assertEqual(arm.tick(), 'fault')

    def test_hold_is_checked_during_transport(self):
        self.edge(True)
        self.arm.stage, self.arm.stamp = 'carrying', 10*MS
        sample = NS(name=ARM+WHEELS, velocity=(0.,)*4+(.4,)*4, position=LIFT+(0.,)*4,
                    header=NS(stamp=NS(sec=0, nanosec=20*MS)))
        self.arm._joint(sample)
        self.assertEqual(self.arm.stage, 'carrying')
        sample.header.stamp.nanosec += 10*MS
        sample.position = CONTACT+(0.,)*4
        self.arm._joint(sample)
        self.assertEqual(self.stops, ['lost_lift_hold'])


if __name__ == '__main__':
    unittest.main()
