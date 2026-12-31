"""Synthetic 10 Hz odometry, no ROS graph, publishers or Gazebo."""
from dataclasses import replace
import os
import unittest
from unittest.mock import Mock, patch

import yaml

from m1_carry import CarryAdvice, plan_carry
from m1_manipulation import CONTACT, Station, attachment_at
from m1_mission_base import Fix, MissionBase, ZERO
from m1_navigation import calibration_center
from p12_plan import SIM

MS = 1_000_000
MOVE = CarryAdvice(0, False, v=.02)
STOP = CarryAdvice(0, False, request_stop=True)
ARRIVE = replace(STOP, arrived=True)


class BaseTest(unittest.TestCase):
    def setUp(self):
        self.t = 10**9
        self.pose = (.855, .5, 0.)
        self.cmd = ZERO
        self.writes = []
        self.allowed = True
        self.pickup = Mock()
        self.pickup.update.return_value = MOVE
        self.base = MissionBase(now=lambda: self.t, read=self._read,
                                pickup=lambda category: self.pickup,
                                station=self._station, permit=lambda *a: self.allowed,
                                write=self._write, record=lambda *a, **kw: None)
        clock = patch('m1_mission_base.monotonic_ns', lambda: self.t)
        clock.start()
        self.addCleanup(clock.stop)
        self.base.start_pickup('tool')

    def _read(self):
        return Fix(self.t, self.t, self.pose, self.cmd == ZERO)

    def _station(self, category, loaded, fix):
        return Station(fix.stamp_ns, fix.pose, 0., None if loaded else (.445, 0., 0.))

    def _write(self, v, w):
        self.cmd = (v, w)
        self.writes.append(self.cmd)

    def step(self):
        self.t += 100*MS
        self.pose = calibration_center(self.pose, *self.cmd, .1)
        return self.base.poll()

    @patch.dict(os.environ, M1_SPEED_PROFILE='p2')
    def test_actual_tracker_uses_a_new_stop_at_each_handoff(self):
        self.run_carry()

    @patch.dict(os.environ, M1_SPEED_PROFILE='p3')
    def test_p3_certified_drive_and_turn_through_writer(self):
        plan = self.run_carry()
        self.assertAlmostEqual(max(v for v, w in self.writes), .060, delta=1e-6)
        self.assertAlmostEqual(max(abs(w) for v, w in self.writes if not v), .048/plan.turn_radius)
        for (v0, w0), (v, w) in zip(self.writes, self.writes[1:]):
            self.assertLessEqual(abs(v-v0), .024+1e-12)
            self.assertLessEqual(abs(w-w0), .16+1e-12)

    def begin_carry(self):
        self.pickup.update.return_value = ARRIVE
        self.assertIsNone(self.step())
        pick = self.step()
        self.assertTrue(pick.authority_released)
        cfg = yaml.safe_load((SIM / 'config/field.yaml').read_text(encoding='utf-8'))
        del cfg['near_order']
        plan = plan_carry(cfg, 'tool', self.pose, attachment_at(pick.station, CONTACT))
        self.base.start_carry(plan)
        self.assertIsNone(self.step())
        self.assertTrue(all(cmd == ZERO for cmd in self.writes))
        return plan

    def run_carry(self):
        plan = self.begin_carry()
        for _ in range(6000):
            place = self.step()
            if place is not None:
                break
        self.assertIsNotNone(place)
        self.assertTrue(place.crossed_gate and place.stopped and place.authority_released)
        self.assertEqual(self.cmd, ZERO)
        # Two entry zeros, then a fresh zero for every mandatory stop.
        joins = sum({a.kind, b.kind} == {'drive', 'arc'}
                    for a, b in zip(plan.segments, plan.segments[1:]))
        self.assertEqual(self.writes.count(ZERO), len(plan.segments)-joins+2)
        return plan

    @patch.dict(os.environ, M1_SPEED_PROFILE='p3')
    def test_p3_rejects_excess_turn_endpoint_speed(self):
        plan = self.begin_carry()
        self.assertEqual(plan.segments[0].v_cap, .048)
        self.base.tracker.update = Mock(return_value=replace(MOVE, v=0., w=.049/plan.turn_radius))
        with self.assertRaisesRegex(ValueError, 'velocity_limit'):
            self.step()
        self.assertTrue(all(cmd == ZERO for cmd in self.writes))

    @patch.dict(os.environ, M1_SPEED_PROFILE='p3')
    def test_p3_rejects_excess_slew(self):
        plan = self.begin_carry()
        self.base.tracker.segment = next(i for i, s in enumerate(plan.segments) if s.v_cap == .060)
        self.base.tracker.update = Mock(return_value=replace(MOVE, v=.025))
        with self.assertRaisesRegex(ValueError, 'velocity_slew'):
            self.step()
        self.assertTrue(all(cmd == ZERO for cmd in self.writes))

    @patch.dict(os.environ, M1_SPEED_PROFILE='p3')
    def test_p3_rejects_excess_rail_speed(self):
        plan = self.begin_carry()
        self.base.tracker.segment = next(i for i, s in enumerate(plan.segments)
                                         if s.start[0] < 3.6 < s.end[0])
        self.pose = (4.08, 0., 0.)
        self.base.tracker.update = Mock(return_value=replace(MOVE, v=.021))
        with self.assertRaisesRegex(ValueError, 'velocity_limit'):
            self.step()
        self.assertTrue(all(cmd == ZERO for cmd in self.writes))

    def test_duplicate_does_not_renew_and_lost_permit_stops(self):
        self.step()
        self.step()
        self.base.poll()
        self.assertEqual(self.writes, [ZERO, (.02, 0.)])
        self.allowed = None
        with self.assertRaisesRegex(ValueError, 'interlock_veto'):
            self.base.poll()
        self.assertEqual(self.cmd, ZERO)
        self.allowed = True
        with self.assertRaisesRegex(ValueError, 'inactive'):
            self.step()
        with self.assertRaisesRegex(ValueError, 'already_started'):
            self.base.start_pickup('food')

    def test_stopped_command_does_not_confirm_feedback(self):
        self.pickup.update.side_effect = (MOVE, STOP, MOVE)
        self.step()
        self.step()
        self.step()
        with self.assertRaisesRegex(ValueError, 'restart_before_stop'):
            self.step()
        self.assertEqual(self.cmd, ZERO)

    def test_new_fix_after_expiry_cannot_revive_motion(self):
        self.step()
        self.step()
        fix = self._read()
        self.t += 120*MS
        self.base.read = lambda: replace(fix, stamp_ns=self.t-20*MS, receipt_ns=self.t-20*MS)
        with self.assertRaisesRegex(ValueError, 'fix_expired'):
            self.base.poll()
        self.assertEqual(self.cmd, ZERO)

    def test_unbound_post_stop_frame(self):
        self.pickup.update.return_value = ARRIVE
        self.base.station = lambda *a: Station(self.t-1, self.pose, 0., (.445, 0., 0.))
        self.step()
        with self.assertRaisesRegex(ValueError, 'unbound_station'):
            self.step()
        self.assertEqual(self.cmd, ZERO)

    def test_bad_command_rejected_before_first_write(self):
        self.pickup.update.return_value = replace(MOVE, w=.11)
        self.step()
        with self.assertRaisesRegex(ValueError, 'velocity_limit'):
            self.step()
        self.assertTrue(all(cmd == ZERO for cmd in self.writes))


if __name__ == '__main__':
    unittest.main()
