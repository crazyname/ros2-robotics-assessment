"""Synthetic P11 scan tests. No ROS graph, commands or simulator input."""
from array import array
from dataclasses import replace
from math import inf, pi
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from m1_carry import LIFT_X, LOAD_DRIVE_SPEED, LOAD_RADIUS, plan_carry, reserve_for_speed
from m1_loaded_scan import check_loaded_scan
from m1_navigation import HULL, MAX_SPEED, scan_stop_distance, scan_veto
from p12_plan import MARGIN, SIM


class LoadedScan(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((SIM / 'config/field.yaml').read_text(encoding='utf-8'))
        with patch.dict(os.environ, M1_SPEED_PROFILE='p2'):
            self.plan = plan_carry(self.cfg, 'tool', (.855, -.5, 0.), (0., 0., .007, 0.), gap=.85)
        self.pose = (3.60, 0., 0.)
        self.ranges = array('f', [2.] * 360)

    def test_masked_front_and_lidar_offset(self):
        for i in range(168, 193):
            self.ranges[i] = inf
        self.ranges[0] = .5
        self.assertAlmostEqual(check_loaded_scan(self.pose, self.ranges, self.plan),
                               .5+.06-.5*pi/360)

    def test_projected_payload_and_lateral_hits(self):
        # The center-only M1 test would accept all three distances.
        for i, r in [(180, .78), (205, .68), (160, .70)]:
            with self.subTest(i=i), self.assertRaisesRegex(ValueError, 'payload_obstacle'):
                data = self.ranges[:]
                data[i] = r
                check_loaded_scan(self.pose, data, self.plan)
        self.ranges[270] = .36
        with self.assertRaisesRegex(ValueError, 'body_obstacle'):
            check_loaded_scan(self.pose, self.ranges, self.plan)

    def test_blind_rail_and_outer_detour(self):
        for pose in ((3.155, .05, 0.), (3.60, 0., pi/2), (3.60, 1.80, 0.)):
            with self.subTest(pose=pose), self.assertRaisesRegex(ValueError, 'low_rail|outside_gate'):
                check_loaded_scan(pose, self.ranges, self.plan)

    def test_certified_speed_tightens_body_and_payload_stops(self):
        with patch.dict(os.environ, M1_SPEED_PROFILE='p1'):
            plan = plan_carry(self.cfg, 'tool', (.855, -.5, 0.), (0., 0., .007, 0.), gap=.85)
        i = next(i for i, s in enumerate(plan.segments) if s.v_cap == LOAD_DRIVE_SPEED)
        pose = plan.segments[i].start
        middle = MARGIN + .010 + (MAX_SPEED+LOAD_DRIVE_SPEED)*.25
        for index, boundary, reason in (
            (0, HULL+middle-.06, 'body_obstacle'),
            (180, LIFT_X+LOAD_RADIUS+middle+.06, 'payload_obstacle'),
        ):
            with self.subTest(reason=reason):
                scan = self.ranges[:]
                scan[index] = boundary / (1-pi/360)
                check_loaded_scan(pose, scan, plan)
                check_loaded_scan(pose, scan, plan, segment=0)  # Stock-speed turn
                with self.assertRaisesRegex(ValueError, reason):
                    check_loaded_scan(pose, scan, plan, segment=i)

    def test_invalid_or_missing_inputs(self):
        for bad in ([inf]*360, [inf]*90+[2.]*270, [2.]*359,
                    *([x]+[2.]*359 for x in (None, -.1, -inf, float('nan'), .16, 9.1))):
            with self.assertRaises(ValueError):
                check_loaded_scan(self.pose, bad, self.plan)
        with self.assertRaisesRegex(ValueError, 'invalid_pose'):
            check_loaded_scan((3.6, float('nan'), 0.), self.ranges, self.plan)
        with self.assertRaisesRegex(ValueError, 'requires_carry_plan'):
            check_loaded_scan(self.pose, self.ranges, replace(self.plan, returning=True))

    @patch.dict(os.environ, M1_SPEED_PROFILE='p3')
    def test_p3_full_stopping_budget_and_narrow_gate(self):
        plan = plan_carry(self.cfg, 'food', (.855, 1.5, 0.), (0., 0., .007, 0.),
                          gap=.85, placed=('tool',))
        gate = next(i for i, leg in enumerate(plan.segments) if leg.start[0] < 3.6 < leg.end[0])
        self.assertEqual(plan.certified_speed(gate), .030)
        for y in (0., .0051, -.006, .010, -.010):
            check_loaded_scan((3.60, y, 0.), self.ranges, plan, segment=gate)
        # Unbound scan checks still reserve the largest tier, and the original
        # strict gate clearance still vetoes offsets beyond the stock limit.
        for y, segment in ((0., None), (.0151, gate), (-.0151, gate)):
            with self.assertRaisesRegex(ValueError, 'outside_gate'):
                check_loaded_scan((3.60, y, 0.), self.ranges, plan, segment=segment)
        for kind, cap in (('drive', .060), ('turn', .048), ('arc', .060)):
            i = next(i for i, leg in enumerate(plan.segments) if leg.kind == kind and leg.v_cap == cap)
            pose = plan.segments[i].start
            stop = MARGIN+.010+cap*.5
            for ray, edge, reason in ((0, HULL+stop-.06, 'body_obstacle'),
                                      (180, LIFT_X+LOAD_RADIUS+stop+.06, 'payload_obstacle')):
                with self.subTest(kind=kind, ray=ray):
                    scan = self.ranges[:]
                    scan[ray] = (edge+.0001)/(1-pi/360)
                    check_loaded_scan(pose, scan, plan, segment=i)
                    scan[ray] = (edge-.0001)/(1-pi/360)
                    for segment in (i, None):
                        with self.assertRaisesRegex(ValueError, reason):
                            check_loaded_scan(pose, scan, plan, segment=segment)

    def test_p3_stowed_scan_veto(self):
        scan = SimpleNamespace(header=SimpleNamespace(frame_id='lidar_link'), ranges=self.ranges,
                               angle_min=-pi, angle_increment=pi/180, range_min=.17, range_max=9.)
        for cap in (.075, .060, .055, .045):
            self.assertAlmostEqual(scan_stop_distance(cap), HULL+MARGIN+.5*cap+.010)
            scan.ranges[0] = (scan_stop_distance(cap)-.06-.0001)/(1-pi/360)
            scan_veto(scan)
            with self.assertRaisesRegex(ValueError, 'obstacle'):
                scan_veto(scan, v_cap=cap)

    def test_arc_handoffs_keep_the_full_online_budget(self):
        with patch.dict(os.environ, M1_SPEED_PROFILE='p2'):
            plan = plan_carry(self.cfg, 'tool', (.855, -.5, 0.), (0., 0., .007, 0.), gap=.85)
        index = next(i for i, s in enumerate(plan.segments) if s.kind == 'arc')
        arc = plan.segments[index]
        self.assertEqual(plan.certified_speed(index), LOAD_DRIVE_SPEED)
        check_loaded_scan(arc.start, self.ranges, plan, segment=index)
        middle = MARGIN + .010 + (MAX_SPEED+LOAD_DRIVE_SPEED)*.25
        for ray, boundary, reason in (
            (0, HULL+middle-.06, 'body_obstacle'),
            (180, LIFT_X+LOAD_RADIUS+middle+.06, 'payload_obstacle'),
        ):
            scan = self.ranges[:]
            scan[ray] = boundary/(1-pi/360)
            check_loaded_scan(arc.start, scan, plan, segment=0)
            for segment in (index-1, index, index+1, None):
                with self.subTest(segment=segment), self.assertRaisesRegex(ValueError, reason):
                    check_loaded_scan(arc.start, scan, plan, segment=segment)
        with self.assertRaisesRegex(ValueError, 'low_rail'):
            check_loaded_scan((3.155, .05, 0.), self.ranges, plan, segment=index)
        with self.assertRaisesRegex(ValueError, 'bad_segment'):
            check_loaded_scan(arc.start, self.ranges, plan, segment=-1)
        unsafe = replace(arc, minimum_gap_m=reserve_for_speed(arc.v_cap))
        with self.assertRaisesRegex(ValueError, 'uncertified_speed'):
            check_loaded_scan(arc.start, self.ranges, replace(plan, segments=(unsafe,)), segment=0)


if __name__ == '__main__':
    unittest.main()
