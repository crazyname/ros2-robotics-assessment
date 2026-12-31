"""Exercise the real command handoff with a synthetic clock and wheel stop."""
import os
from time import monotonic_ns
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from m1_carry import RETURN_STAGE_X, STOW_DRIVE_SPEED
from m1_manipulation import LIFT, ZONES
from m1_navigation import STOW, calibration_center, scan_stop_distance
from m1_transport import ReturnTransit, Transport, Withdrawal, MS
from p12_plan import config


class TransportTest(unittest.TestCase):
    def setUp(self):
        self.pose = (.853, .49992, .0003)
        self.a = NS(ready=lambda: True, tick=lambda: 'carrying', stage='carrying',
                    sealed=True, speed=0., q=LIFT, stamp=1000*MS, receipt=monotonic_ns(),
                    category='tool', attachment=(.00119,.00049,.00727,0.),
                    station=NS(base_xyyaw=self.pose))
        self.n = NS(arm_task=self.a, sealed=True, local_mode='deliver', zero={'limited_ns': 500*MS},
                    still=[600*MS,700*MS,800*MS], sim=self.a.stamp,
                    pair=(self.a.stamp,0,self.pose), record=lambda *args,**kw: None,
                    passive_motion=None, camera_holding=True, docking=None, local_phase=None,
                    rack_search=True, passive_odom=True, rack_advance=None,
                    summary={'lift_confirmed': True})
        self.t = Transport(self.n,config())
        self.t.moving = True
        self.n.camera_holding = False

    def test_single_use_and_seal(self):
        t,n = self.t,self.n
        t.braking = False
        n.zero = None
        t.scan_stamp = n.pair[0]
        t.command = t.scan_stamp,.01,0.
        t.verify(.01,0.)
        with self.assertRaisesRegex(ValueError, 'unbound_carry_command'):
            t.verify(.01,0.)
        n.sealed = False
        with self.assertRaisesRegex(ValueError, 'lost_carry_hold'):
            t.verify(.01,0.)

    def test_drop_to_zero(self):
        t,n = self.t,self.n
        n.zero = None
        n.begin_stop = lambda: setattr(n, 'zero', {'limited_ns':0})
        t.command = n.pair[0],.01,0.
        t.withdraw(n.pair[0], 'no_exact_wheel')
        self.assertIsNone(t.command)
        self.assertTrue(t.braking)
        self.assertIsNotNone(n.zero)
        with self.assertRaisesRegex(ValueError, 'unbound_carry_command'):
            t.verify(.01,0.)

    def test_sim_clock_phase_and_leg_timing(self):
        self.run_timed_route('p1')

    def test_p2_arc_timing_and_stop_proofs(self):
        self.run_timed_route('p2')

    def test_p3_timing_and_stop_proofs(self):
        self.n.summary['bar_gap'] = .85
        self.run_timed_route('p3')

    def run_timed_route(self, profile):
        n, arm = self.n, self.a
        ranges = [2.] * 360
        command = (0., 0.)
        reverse = []
        events = {}
        n.record = lambda name, **values: events.setdefault(name, []).append((n.sim, values))
        n.camera_holding = True
        n.passive_match = lambda: object()
        n.passive_fresh = lambda fix, now: True
        n.exclusive = lambda: True
        n.guard = lambda **kwargs: None
        n.record_stop = lambda: None
        n.rack_probe = NS(current=lambda stamp, now: True, clouds={})
        n.recent = lambda label, now: ((0.,)*4, STOW, (0.,)*4)
        transit = self.t

        def write(v=0., w=0., *, passive_deadline=None):
            nonlocal command
            if v or w:
                transit.verify(v, w)
                if isinstance(transit, Withdrawal):
                    reverse.append(v)
                    self.assertLess(v, 0.)
            command = v, w
            n.last_write = n.sim

        def begin_stop():
            write()
            n.zero = {'limited_ns': n.sim+10*MS}
            n.still.clear()

        def tick():
            pose = calibration_center(n.pair[2], *command, .1)
            n.sim += 100*MS
            n.pair = (n.sim, n.sim, pose)
            arm.stamp = arm.receipt = n.sim
            if n.zero:
                n.still[:] = [*n.still[-2:], n.sim]
            n.scans = {n.sim: (n.sim, 1.9)}
            n.rack_probe.clouds = {n.sim: None}
            if transit.moving:
                transit.scan(n.sim, ranges)

        def wait_for(ready, timeout, failure, *, camera_monitor=None, require_pair=True):
            for _ in range(int(timeout*10)):
                tick()
                if camera_monitor is not None:
                    camera_monitor()
                if ready():
                    return
            self.fail(failure)

        def stop(*, renewing):
            begin_stop()
            for _ in range(3):
                tick()
            return {'confirmed_ns': n.sim}

        def start_place(station):
            self.assertIsNotNone(n.zero)
            self.assertGreaterEqual(len(n.still), 3)
            self.assertGreaterEqual(n.still[-1]-n.still[0], 120*MS)
            arm.stage, arm.sealed, n.sealed = 'retracted', False, False

        n.write, n.begin_stop, n.wait_for, n.stop = write, begin_stop, wait_for, stop
        n.last_write = n.sim
        arm.tick = lambda: arm.stage
        arm.start_place = start_place
        arm.fault_reason, arm.cancel = None, Mock()
        floor = NS(floor_z=0., station=lambda pose: pose)
        with (patch.dict(os.environ, M1_SPEED_PROFILE=profile),
              patch('m1_transport.monotonic_ns', lambda: n.sim),
              patch('m1_transport.carry_tilt', return_value=0.),
              patch('m1_transport.measure_floor', return_value=floor)):
            transit = Transport(n, config())
            transit.run()
            item = transit.item_timing(250*MS, 600*MS)
            phase = item['phase_sim_ns']
            self.assertEqual(set(phase), {'search_observe', 'dock_pick', 'carry', 'place_stow',
                                          'withdrawal', 'return'})
            self.assertEqual((phase['search_observe'], phase['dock_pick']), (250*MS, 600*MS))
            self.assertEqual(n.sim-events['place_retracted'][0][0], 1000*MS)
            self.assertGreaterEqual(phase['place_stow'], 1000*MS)
            self.assert_leg_timing(item['carry_segments'], transit.plan, phase['carry'])

            n.local_mode, n.arm_task = 'deliver_all', None
            transit = Withdrawal(n, config(), 'tool')
            proof = transit.run()
            self.assertTrue(reverse)
            self.assertLessEqual(abs(n.pair[2][0]-RETURN_STAGE_X), .004)
            self.assertGreater(n.pair[0], proof['confirmed_ns'])
            started = n.sim
            transit = ReturnTransit(n, config(), 'tool', -.5, placed=('tool',))
            transit.run()
            self.assert_leg_timing(transit.timing.rows, transit.plan, n.sim-started)
            arm.cancel.assert_not_called()

    def assert_leg_timing(self, rows, plan, elapsed):
        self.assertEqual(len(rows), len(plan.segments))
        if plan.speed_profile == 'p2':
            self.assertTrue(any(row['arc_sim_ns'] > 0 for row in rows))
            self.assertTrue(any(row.get('arc_rejection') == 'rail_band' for row in rows))
        if plan.speed_profile == 'p3':
            self.assertEqual(max(r['v_cap'] for r in rows), .075 if plan.returning else .060)
            self.assertEqual(max(r['v_cap'] for r in rows if r['kind'] == 'turn'),
                             .055 if plan.returning else .048)
            self.assertTrue(any(r['arc_sim_ns'] > 0 for r in rows))
            for index, reason in plan.arc_rejections:
                self.assertEqual(rows[index]['arc_rejection'], reason)
        total = 0
        for i, (row, leg) in enumerate(zip(rows, plan.segments, strict=True)):
            self.assertEqual((row['segment'], row['kind'], row['v_cap']), (i, leg.kind, leg.v_cap))
            drive, turn, stop = (row[k] for k in ('drive_sim_ns', 'turn_sim_ns', 'stop_proof_sim_ns'))
            arc = row.get('arc_sim_ns', 0)
            self.assertEqual(arc > 0, leg.kind == 'arc')
            self.assertEqual(stop == 0, plan.continuous(i))
            self.assertEqual(drive > 0, leg.kind == 'drive')
            self.assertEqual(turn > 0, leg.kind == 'turn')
            total += drive+turn+arc+stop
        self.assertEqual(total, elapsed)

    @patch.dict(os.environ, M1_SPEED_PROFILE='p2')
    def test_watchdog_at_tangent_requires_fresh_wheel_proof(self):
        self.watchdog_at_tangent()

    @patch.dict(os.environ, M1_SPEED_PROFILE='p3')
    def test_p3_watchdog_at_tangent(self):
        self.watchdog_at_tangent()

    def watchdog_at_tangent(self):
        n = self.n
        n.camera_holding = True
        transit = Transport(n, config())
        transit.moving = True
        n.camera_holding = False
        tracker = transit.tracker
        index = next(i for i, s in enumerate(transit.plan.segments) if s.kind == 'arc')
        pose = transit.plan.segments[index].start
        tracker.segment = index-1
        tracker.last = (pose, n.sim-100*MS)
        tracker.speed = .012
        n.pair = (n.sim, n.sim, pose)
        n.zero = None
        transit.braking = False
        n.last_write = n.sim-180*MS
        n.begin_stop = lambda: setattr(n, 'zero', {'limited_ns': n.sim+10*MS})
        n.record_stop = Mock()
        n.rack_probe = NS(current=lambda stamp, now: True, clouds={})
        n.passive_match = lambda: object()
        n.passive_fresh = lambda fix, now: True
        writes = []

        def write(v=0., w=0., *, passive_deadline=None):
            if v or w:
                transit.verify(v, w)
                writes.append((v, w))
            n.last_write = n.sim

        n.write = write
        n.still.clear()
        with (patch('m1_transport.monotonic_ns', lambda: n.sim),
              patch('m1_transport.carry_tilt', return_value=0.)):
            transit.step()
            self.assertTrue(transit.braking and tracker.revoked)
            self.assertEqual((tracker.speed, tracker.turn), (0., 0.))
            for i in range(4):
                n.sim += 100*MS
                self.a.stamp = self.a.receipt = n.sim
                n.pair = (n.sim, n.sim, pose)
                n.rack_probe.clouds[n.sim] = None
                n.still.append(n.sim)
                transit.scan(n.sim, [2.]*360)
                transit.step()
                if i < 3:
                    self.assertFalse(writes)
                    self.assertEqual(tracker.segment, index-1)
            n.record_stop.assert_called_once()
            self.assertEqual(tracker.segment, index)
            self.assertEqual(len(writes), 1)
            self.assertGreater(writes[0][0], 0.)
            self.assertLessEqual(writes[0][0], .024)

    @patch.dict(os.environ, M1_SPEED_PROFILE='p2')
    def test_return_arc_rechecks_buffered_scan_before_motion(self):
        self.check_buffered_scan(STOW_DRIVE_SPEED)

    @patch.dict(os.environ, M1_SPEED_PROFILE='p3')
    def test_p3_return_arc_rechecks_buffered_scan(self):
        self.check_buffered_scan(.075)

    @patch.dict(os.environ, M1_SPEED_PROFILE='p3')
    def test_p3_return_rechecks_higher_cap_at_tangent(self):
        self.check_buffered_scan(.075, handoff=True)

    def check_buffered_scan(self, cap, *, handoff=False):
        n = self.n
        n.local_mode, n.arm_task, n.camera_holding, n.sealed = 'deliver_all', None, True, False
        n.recent = lambda label, now: ((0.,)*4, STOW, (0.,)*4)
        n.rack_probe = NS(current=lambda stamp, now: True)
        n.passive_match = lambda: object()
        n.passive_fresh = lambda fix, now: True
        n.pair = (n.sim, n.sim, (RETURN_STAGE_X, ZONES['tool'], 0.))
        transit = ReturnTransit(n, config(), 'tool', -.5, placed=('tool',))
        transit.moving = True
        n.camera_holding, n.zero = False, None
        index = next(i for i, s in enumerate(transit.plan.segments) if s.kind == 'arc'
                     and (not handoff or s.v_cap < cap))
        transit.tracker.segment = index
        leg = transit.plan.segments[index]
        if handoff:
            self.assertEqual(transit.plan.segments[index+1].v_cap, cap)
            transit.tracker.last = leg.end, n.sim
            transit.tracker.speed = .012
            transit.braking = False
        else:
            self.assertEqual(leg.v_cap, cap)
        n.sim += 100*MS
        n.last_write = monotonic_ns()
        n.pair = (n.sim, n.sim, leg.end if handoff else leg.start)
        n.scans = {n.sim: (n.sim, scan_stop_distance(cap))}
        transit.scan(n.sim, [2.]*360)
        with self.assertRaisesRegex(ValueError, 'obstacle'):
            transit.step()
