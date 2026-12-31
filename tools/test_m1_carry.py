"""Closed-loop kinematic exercises. No ROS, Gazebo or physical placement claims."""
from dataclasses import replace
import json
from math import ceil, cos, dist, nextafter, pi, sin
import os
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from audit_m1_local import held_motion
from m1_carry import (CONTACT_X, LIFT_X, LOAD_DRIVE_SPEED, LOAD_TURN_RADIUS, PIVOT, RAIL_SLOW_M,
                      RAIL_CENTER_LIMIT,
                      RAIL_SPEED, RETURN_STAGE_X, STOW_DRIVE_SPEED, STOW_TURN_RADIUS, TURN_RADIUS,
                      MAX_SAMPLE_M, CarryTracker, Segment, _base, _clearance, _forward,
                      _obstacles, _p3_certify, _smooth, _sweep, plan_carry, plan_return, plan_search_transit,
                      reserve_for_speed)
from m1_manipulation import ZONES
from m1_navigation import HULL, MAX_SPEED, MAX_TURN, RESERVE, TRACK_LIMIT, calibration_center, wrap
from p12_plan import SIM
from training_sim.field import world_document


DT_NS = 100_000_000
SEAL = (0., 0., .007, 0.)


class CarryRoutes(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((SIM / 'config/field.yaml').read_text(encoding='utf-8'))
        # No category-to-bay lookup is available to the planner.
        self.near_order = self.cfg.pop('near_order')

    def follow(self, plan, *, require_crossing=True, obstacles=None):
        self.assertFalse(plan.motion_authorized)
        self.assertGreater(plan.minimum_gap_m, RESERVE)
        controller = CarryTracker(plan, require_crossing=require_crossing)
        pose = plan.poses[0]
        halted, stops, crossings = 3, 0, 0
        previous = (0., 0.)
        trace = []
        joins = 0
        for step in range(1, 6001):
            segment = controller.segment
            command = controller.update(pose, step*DT_NS, stopped=halted >= 3)
            if obstacles is not None:
                trace.append(pose)
            self.assertFalse(command.motion_authorized)
            self.assertGreaterEqual(command.v, 0.)
            self.assertLessEqual(abs(command.w), MAX_TURN)
            leg = plan.segments[segment]
            self.assertLessEqual(abs(command.v-previous[0]), .024+1e-12)
            self.assertLessEqual(abs(command.w-previous[1]), .16+1e-12)
            previous = command.v, command.w
            if plan.rail_band[0] <= pose[0] <= plan.rail_band[1]:
                self.assertLessEqual(command.v, RAIL_SPEED+1e-12)
                sweep_cap = MAX_SPEED
            else:
                sweep_cap = leg.v_cap
            self.assertLessEqual(command.v+plan.turn_radius*abs(command.w), sweep_cap+1e-12)
            if command.segment != segment:
                self.assertEqual(command.segment, segment+1)
                successor = plan.segments[command.segment]
                if {leg.kind, successor.kind} == {'drive', 'arc'}:
                    self.assertEqual(leg.end, successor.start)
                    if plan.speed_profile == 'p3':
                        self.assertLessEqual(command.v+plan.turn_radius*abs(command.w),
                                             min(leg.v_cap, successor.v_cap)+1e-12)
                    else:
                        self.assertEqual(leg.v_cap, successor.v_cap)
                    self.assertFalse(command.request_stop)
                    self.assertGreater(command.v, 0.)
                    joins += 1
                else:
                    self.assertTrue(command.request_stop)
                    self.assertGreaterEqual(halted, 3)
            if command.request_stop:
                self.assertEqual((command.v, command.w), (0., 0.))
                stops += halted == 0
                halted += 1
            else:
                halted = 0
            if command.arrived:
                self.assertEqual(command.crossed, require_crossing)
                self.assertTrue(command.request_stop)
                self.assertEqual(crossings, int(require_crossing))
                self.assertEqual(joins, 2*sum(s.kind == 'arc' for s in plan.segments))
                self.assertEqual(stops, len(plan.segments)-joins)
                self.assertGreaterEqual(halted, 4)
                if obstacles is not None:
                    gaps = _clearance(np.asarray(trace), obstacles, plan.returning)
                    self.assertGreater(float(gaps.min())-.5*.1*max(controller.speed_caps),
                                       plan.minimum_gap_m-TRACK_LIMIT)
                    if plan.speed_profile == 'p3' and require_crossing and not plan.returning:
                        self.check_held_motion(plan, np.asarray(trace))
                self.assertLessEqual(dist(pose[:2], plan.goal[:2]), .005)
                self.assertLessEqual(abs(pose[2]), .003)
                return step
            updated = calibration_center(pose, command.v, command.w, DT_NS*1e-9)
            if plan.speed_profile == 'p3':
                self.assertLessEqual(dist(pose[:2], updated[:2]), .0075+1e-12)
                crosses = (leg.start[0]-plan.rail_x)*(leg.end[0]-plan.rail_x) < 0.
                if leg.kind == 'drive' and crosses and plan.rail_band[0] <= pose[0] <= plan.rail_band[1]:
                    self.assertLessEqual(abs(pose[1]), .010)
                    self.assertEqual(abs(leg.end[2]), pi if plan.returning else 0.)
                    front, rear = (.34, .34) if plan.returning else (.768, .275)
                    if -front-.038 <= pose[0]-plan.rail_x <= rear+.038:
                        self.assertAlmostEqual(command.v, RAIL_SPEED)
            if (pose[0] < plan.rail_x) != (updated[0] < plan.rail_x):
                self.assertEqual(updated[0] < pose[0], plan.returning)
                self.assertLessEqual(max(abs(pose[1]), abs(updated[1])), .010)
                self.assertEqual(leg.kind, 'drive')
                self.assertEqual(abs(leg.end[2]), pi if plan.returning else 0.)
                self.assertLessEqual(abs(wrap(pose[2]-leg.end[2])), .010)
                crossings += 1
            pose = updated
        self.fail('no terminal stop within 600 simulated seconds')

    def check_held_motion(self, plan, trace):
        # Exercise the unmodified audit on a rigid, level box at the coarser
        # controller cadence. This checks kinematics, not physics or seal slip.
        chassis = np.zeros((len(trace), 9))
        chassis[:, 0] = np.arange(len(trace))*DT_NS
        chassis[:, 2:4] = trace[:, :2]
        yaw = trace[:, 2]
        chassis[:, 7:9] = np.column_stack((np.sin(yaw/2), np.cos(yaw/2)))
        load = chassis.copy()
        load[:, 2:4] += LIFT_X*np.column_stack((np.cos(yaw), np.sin(yaw)))
        load[:, 4] = .18
        held = held_motion(dict(self.cfg, bar_gap=plan.rail_gap_m), chassis, load)
        self.assertLessEqual(held['max_step_mm'], 6.+1e-9)
        self.assertLess(held['max_relative_drift_mm'], 1e-9)
        self.assertTrue(all(item['passed'] for item in held['rail'].values()))

    def test_unlabelled_bays_and_occupied_zones(self):
        for category, zone_y in ZONES.items():
            for bay in self.cfg['storage_columns']:
                for gap in (.85, 1., 1.05):
                    with self.subTest(category=category, bay=bay, gap=gap):
                        plan = plan_carry(self.cfg, category, (.855, bay, 0.), SEAL,
                                          placed=set(ZONES)-{category}, gap=gap)
                        self.assertEqual(plan.goal, (4.85-CONTACT_X, zone_y, 0.))
                        self.follow(plan)
                        # Separate measured STOW start. No implicit retreat from contact.
                        back = plan_return(self.cfg, category, bay, (RETURN_STAGE_X, zone_y, 0.),
                                           placed=(category,), gap=gap)
                        self.assertLess(dist(back.goal, (.58, bay, 0.)), 1e-12)
                        self.follow(back)

    def test_attachment_compensation_and_origin_refusal(self):
        offset = (.006, -.004, .011, .01)
        plan = plan_carry(self.cfg, 'tool', (.849, -1.496, 0.), offset)
        self.assertAlmostEqual(plan.goal[0]+CONTACT_X+offset[0], 4.85)
        self.assertAlmostEqual(plan.goal[1]+offset[1], .45)
        with self.assertRaisesRegex(ValueError, 'load_mismatch'):
            plan_carry(self.cfg, 'tool', (.855, 0., 0.), SEAL)
        with self.assertRaisesRegex(ValueError, 'requires_stowed_departure'):
            plan_return(self.cfg, 'tool', -.5, plan.goal, placed=('tool',))
        with self.assertRaisesRegex(ValueError, 'insufficient_sweep'):
            plan_carry(dict(self.cfg, bar_diameter=.30), 'food', (.855, 1.5, 0.), SEAL)

    def test_baseline_and_p1_keep_route_and_stop_handoffs(self):
        plans = {}
        for profile in ('baseline', 'p1'):
            with patch.dict(os.environ, M1_SPEED_PROFILE=profile):
                carry = plan_carry(self.cfg, 'tool', (.855, -.5, 0.), SEAL)
                back = plan_return(self.cfg, 'tool', -.5, (RETURN_STAGE_X, ZONES['tool'], 0.),
                                   placed=('tool',))
                search = plan_search_transit(self.cfg, 'tool', (.58, -.5, 0.), .5)
            plans[profile] = carry, back, search
        for stock, fast, cap, crossing in zip(
                plans['baseline'], plans['p1'], (LOAD_DRIVE_SPEED, STOW_DRIVE_SPEED, STOW_DRIVE_SPEED),
                (True, True, False), strict=True):
            self.assertEqual(stock.poses, fast.poses)
            self.assertEqual(stock.turn_radius, TURN_RADIUS)
            self.assertEqual(max(s.v_cap for s in stock.segments), MAX_SPEED)
            self.assertEqual(max(s.v_cap for s in fast.segments), cap)
            for leg in fast.segments:
                self.assertGreater(leg.minimum_gap_m, reserve_for_speed(leg.v_cap))
                if leg.kind == 'turn':
                    self.assertEqual(leg.v_cap, MAX_SPEED)
            self.assertLess(self.follow(fast, require_crossing=crossing),
                            self.follow(stock, require_crossing=crossing))

        with patch.dict(os.environ, M1_SPEED_PROFILE='invalid'):
            with self.assertRaisesRegex(ValueError, 'invalid_m1_speed_profile'):
                plan_search_transit(self.cfg, 'tool', (.58, -.5, 0.), .5)
        with patch.dict(os.environ):
            os.environ.pop('M1_SPEED_PROFILE', None)
            self.assertEqual(plan_carry(self.cfg, 'tool', (.855, -.5, 0.), SEAL).speed_profile, 'p3')

    @patch.dict(os.environ, M1_SPEED_PROFILE='p3')
    def test_p3_strict_tiers_and_turn_endpoint_limits(self):
        carry = plan_carry(self.cfg, 'tool', (.855, .5, 0.), SEAL)
        back = plan_return(self.cfg, 'tool', .5, (RETURN_STAGE_X, .45, 0.), placed=('tool',))
        self.assertAlmostEqual(reserve_for_speed(.075), .0925)
        self.assertAlmostEqual(reserve_for_speed(.060), .085)
        for plan, drive, turn in ((carry, (.060, .050, .040, .030), (.048, .040, .030)),
                                  (back, (.075, .060, .045, .030), (.055, .045, .030))):
            for kind, caps in (('drive', drive), ('turn', turn), ('arc', drive)):
                leg = next(s for s in plan.segments if s.kind == kind)

                def certify(gap):
                    return _p3_certify(leg, gap, plan.returning, plan.rail_x, plan.rail_gap_m)

                for i, cap in enumerate(caps):
                    with self.subTest(returning=plan.returning, kind=kind, cap=cap):
                        threshold = reserve_for_speed(cap)
                        fast = certify(nextafter(threshold, 1.))
                        self.assertEqual(fast.v_cap, cap)
                        tracker = CarryTracker(replace(plan, segments=(fast,)))
                        if kind == 'turn':
                            # The return staging pose is inside the slow band.
                            pivot = replace(fast, start=(1., 0., 0.), end=_base((1.+PIVOT, 0.), 1.))
                            tracker = CarryTracker(replace(plan, segments=(pivot,)))
                            advice = tracker.update(pivot.start, DT_NS, stopped=True)
                            self.assertEqual(advice.v, 0.)
                            self.assertAlmostEqual(advice.w, min(MAX_TURN, cap/plan.turn_radius))
                        if i+1 < len(caps):
                            self.assertEqual(certify(threshold).v_cap, caps[i+1])
                        else:
                            with self.assertRaisesRegex(ValueError, 'insufficient_sweep'):
                                certify(threshold)
                        for bad in (replace(fast, minimum_gap_m=threshold), replace(fast, v_cap=.046)):
                            with self.assertRaisesRegex(ValueError, 'uncertified_speed'):
                                CarryTracker(replace(plan, segments=(bad,)))

    @patch.dict(os.environ, M1_SPEED_PROFILE='p3')
    def test_p3_asymmetric_band_and_physical_crossing(self):
        carry = plan_carry(self.cfg, 'food', (.855, 1.5, 0.), SEAL, placed=('tool',))
        back = plan_return(self.cfg, 'food', .5, (RETURN_STAGE_X, 1.35, 0.), placed=('food',))
        for plan, west, east, cap in ((carry, 2.75, 4.08, .060), (back, 3.10, 4.10, .075)):
            tracker = CarryTracker(plan)
            tracker.segment = next(i for i, s in enumerate(plan.segments)
                                   if s.kind == 'drive' and s.v_cap == cap)
            for x in (west, 3.60, east):
                self.assertEqual(tracker.command_limits(x), (RAIL_SPEED, MAX_SPEED))
            for x in (west-.001, east+.001):
                self.assertEqual(tracker.command_limits(x), (cap, cap))
                self.assertEqual(tracker.command_limits(x, approach=True), (RAIL_SPEED, MAX_SPEED))
            # Detect a displaced centerline even before the axle crosses.
            x, h = (3.90, pi) if plan.returning else (2.90, 0.)
            bad = Segment('drive', (x, .011, h), (x+cos(h), .011, h), cap, .15)
            tracker = CarryTracker(replace(plan, segments=(bad,)))
            with self.assertRaisesRegex(ValueError, 'not_center_crossing'):
                tracker.update(bad.start, DT_NS, stopped=True)
        self.assertEqual(carry.segments[10].v_cap, MAX_SPEED)
        # The original 4.115 is an axle waypoint. Its entry tangent would
        # already be turning during the physical crossing, so keep the pivot.
        self.assertIn((10, 'arc_geometry_or_rail'), carry.arc_rejections)
        self.assertEqual(carry.segments[12].kind, 'arc')
        self.assertEqual(back.segments[2].kind, 'arc')
        for plan in (carry, back):
            for arc in (s for s in plan.segments if s.kind == 'arc'):
                for theta in np.linspace(arc.start_angle, arc.end_angle, 101):
                    x = _base(arc.arc_point(theta), theta+arc.direction*pi/2)[0]
                    west, east = plan.rail_band
                    self.assertFalse(west-TRACK_LIMIT <= x <= east+TRACK_LIMIT)

    @patch.dict(os.environ, M1_SPEED_PROFILE='p3')
    def test_p3_narrow_gate_and_pose_jump_latch(self):
        wide, narrow = (plan_carry(self.cfg, 'food', (.855, 1.5, 0.), SEAL,
                                   placed=('tool',), gap=gap) for gap in (1., .85))
        self.assertEqual((wide.segments[9].v_cap, narrow.segments[9].v_cap), (.060, .030))
        self.assertEqual(narrow.segments[5].v_cap, .040)
        self.assertEqual(narrow.segments[6].v_cap, .040)
        self.assertEqual(narrow.segments[10].v_cap, MAX_SPEED)
        for cap in (.060, .050, .040):
            with self.assertRaisesRegex(ValueError, 'uncertified_speed'):
                CarryTracker(replace(narrow, segments=(replace(wide.segments[9], v_cap=cap),)))
        # At the exact strict clearance threshold a tier is rejected; the
        # next wider representable gap qualifies. No scan or stop thresholds
        # are changed. Test only supported gaps.
        gate = wide.segments[9]
        for cap, fallback in ((.060, .050), (.050, .040), (.040, .030)):
            boundary = 2*(RAIL_CENTER_LIMIT+HULL+reserve_for_speed(cap))
            self.assertEqual(_p3_certify(gate, .2, False, wide.rail_x, boundary).v_cap, fallback)
            self.assertEqual(_p3_certify(gate, .2, False, wide.rail_x, nextafter(boundary, 1.)).v_cap, cap)
        # The lower gate tier still traverses with the unchanged hard slow-band
        # cap, original slew, complete crossing, and terminal stop proof.
        self.follow(replace(narrow, segments=(narrow.segments[9],)))
        back = plan_return(self.cfg, 'tool', .5, (RETURN_STAGE_X, .45, 0.), placed=('tool',))
        for plan in (wide, back):
            leg = next(s for s in plan.segments if s.kind == 'drive')
            tracker = CarryTracker(replace(plan, segments=(leg,)))
            tracker.update(leg.start, DT_NS, stopped=True)
            jump = (*_forward(leg.start, leg.v_cap*.1+.00201), leg.start[2])
            for pose in (jump, leg.start):
                with self.assertRaisesRegex(ValueError, 'carry_pose_jump'):
                    tracker.update(pose, 2*DT_NS, stopped=False)

    def test_narrow_sweep_downgrades_only_the_affected_drive(self):
        with patch.dict(os.environ, M1_SPEED_PROFILE='p1'):
            plan = plan_carry(dict(self.cfg, bar_diameter=.09), 'tool',
                              (.855, 1.5, 0.), SEAL, gap=.85)
        downgraded = [s for s in plan.segments if s.kind == 'drive'
                      and RESERVE < s.minimum_gap_m <= reserve_for_speed(LOAD_DRIVE_SPEED)]
        self.assertTrue(downgraded)
        self.assertTrue(all(s.v_cap == MAX_SPEED for s in downgraded))
        self.assertTrue(any(s.v_cap == LOAD_DRIVE_SPEED for s in plan.segments))
        self.follow(plan)
        at_limit = replace(downgraded[0], v_cap=LOAD_DRIVE_SPEED,
                           minimum_gap_m=reserve_for_speed(LOAD_DRIVE_SPEED))
        with self.assertRaisesRegex(ValueError, 'uncertified_speed'):
            CarryTracker(replace(plan, segments=(at_limit,)))
        with patch.dict(os.environ, M1_SPEED_PROFILE='p2'):
            smooth = plan_carry(dict(self.cfg, bar_diameter=.09), 'tool',
                                (.855, 1.5, 0.), SEAL, gap=.85)
        self.assertEqual(smooth.segments[2].kind, 'arc')
        self.assertIn((4, 'adjacent_clearance'), smooth.arc_rejections)
        self.assertEqual(smooth.segments[4:], plan.segments[4:])
        self.follow(smooth)

    def test_arc_envelope_sampling_and_certification(self):
        with patch.dict(os.environ, M1_SPEED_PROFILE='p2'):
            plan = plan_carry(self.cfg, 'food', (.849, 1.504, 0.), (.006, -.004, .011, .01),
                              placed=('tool',), gap=.85)
        obs = tuple(_obstacles(self.cfg, .85, 1.5, ('tool',)))
        arcs = [s for s in plan.segments if s.kind == 'arc']
        self.assertEqual({s.direction for s in arcs}, {-1, 1})
        for leg in arcs:
            # Independently reconstruct the axle from the two endpoint tangents.
            delta = wrap(leg.end[2]-leg.start[2])
            span = (leg.radius+plan.turn_radius)*abs(delta)
            n = ceil(span/MAX_SAMPLE_M)
            samples = []
            for i in range(n+1):
                h = leg.start[2]+delta*i/n
                axle = (leg.center[0]+leg.direction*leg.radius*sin(h),
                        leg.center[1]-leg.direction*leg.radius*cos(h))
                samples.append(_base(axle, h))
                self.assertGreater(abs(axle[0]-plan.rail_x), RAIL_SLOW_M+plan.turn_radius)
            self.assertLess(dist(samples[0], leg.start), 1e-12)
            self.assertLess(dist(samples[-1], leg.end), 1e-12)
            bound = _clearance(np.asarray(samples), obs, False).min()-span/(2*n)
            self.assertAlmostEqual(leg.minimum_gap_m, bound, places=12)
            self.assertGreater(bound, reserve_for_speed(leg.v_cap))
            for bad in (replace(leg, direction=-leg.direction), replace(leg, radius=0.),
                        replace(leg, center=None), replace(leg, end_angle=leg.start_angle)):
                with self.assertRaisesRegex(ValueError, 'invalid_arc'):
                    CarryTracker(replace(plan, segments=(bad,)))
            for cap in (MAX_SPEED, LOAD_DRIVE_SPEED):
                bad = replace(leg, v_cap=cap, minimum_gap_m=reserve_for_speed(cap))
                with self.assertRaisesRegex(ValueError, 'uncertified_speed'):
                    CarryTracker(replace(plan, segments=(bad,)))
        self.follow(plan, obstacles=obs)

    def test_corner_rejected_with_real_obstacle_keeps_certified_pivot(self):
        start = (RETURN_STAGE_X, ZONES['tool'], 0.)
        with patch.dict(os.environ, M1_SPEED_PROFILE='p1'):
            plan = plan_return(self.cfg, 'tool', .5, start, placed=('tool',), gap=.85)
        # A 40 mm protrusion toward the aisle misses the P1 pivot but clips
        # the swept reserve on the inside of the west return bend.
        obs = (*_obstacles(self.cfg, .85, None, ('tool',)), (1.26, -.5, .10, .10))
        gaps = _sweep(plan.segments, obs, True, plan.turn_radius)
        legs = [replace(s, minimum_gap_m=g) for s, g in zip(plan.segments, gaps, strict=True)]
        self.assertTrue(all(s.minimum_gap_m > reserve_for_speed(s.v_cap) for s in legs))
        original = legs.copy()
        rejected = _smooth(legs, obs, True, plan.turn_radius, plan.rail_x)
        self.assertIn((4, 'insufficient_sweep'), rejected)
        self.assertEqual(legs, original)
        self.follow(replace(plan, segments=tuple(legs), minimum_gap_m=min(gaps), speed_profile='p2'),
                    obstacles=obs)
        # P3 may accept the east bend without compromising the west fallback.
        legs = [_p3_certify(s, g, True, plan.rail_x, .85)
                for s, g in zip(plan.segments, gaps, strict=True)]
        pivot = legs[4]
        rejected = _smooth(legs, obs, True, plan.turn_radius, plan.rail_x, p3_gap=.85)
        self.assertEqual(legs[2].kind, 'arc')
        self.assertIn((4, 'insufficient_sweep'), rejected)
        self.assertEqual(legs[4], pivot)
        self.follow(replace(plan, segments=tuple(legs), speed_profile='p3',
                            minimum_gap_m=min(s.minimum_gap_m for s in legs)), obstacles=obs)

    def test_arc_tracking_faults_latch(self):
        with patch.dict(os.environ, M1_SPEED_PROFILE='p2'):
            plan = plan_carry(self.cfg, 'tool', (.855, .5, 0.), SEAL)
        arc = next(s for s in plan.segments if s.kind == 'arc')
        plan = replace(plan, segments=(arc,))

        def offset(dr, dh):
            theta = arc.start_angle
            axle = _forward((*arc.center, theta), arc.radius+dr)
            return _base(axle, arc.start[2]+dh)

        for dr, dh, reason in ((.0105, 0., 'arc_deviation'), (0., .0105, 'arc_deviation'),
                               (.0098, .0096, 'arc_deviation'), (.0125, 0., 'pose_jump')):
            with self.subTest(dr=dr, dh=dh):
                tracker = CarryTracker(plan)
                tracker.update(arc.start, DT_NS, stopped=True)
                if reason == 'arc_deviation':
                    tracker.update(offset(dr/2, dh/2), 2*DT_NS, stopped=False)
                with self.assertRaisesRegex(ValueError, reason):
                    tracker.update(offset(dr, dh), 3*DT_NS, stopped=False)
                with self.assertRaisesRegex(ValueError, reason):
                    tracker.update(arc.start, 4*DT_NS, stopped=True)
        tracker = CarryTracker(plan)
        with self.assertRaisesRegex(ValueError, 'unconfirmed_start'):
            tracker.update(arc.start, DT_NS, stopped=False)
        tracker = CarryTracker(plan)
        for i in range(1, 11):
            tracker.update(arc.start, i*DT_NS, stopped=i == 1)
        with self.assertRaisesRegex(ValueError, 'stalled'):
            tracker.update(arc.start, 11*DT_NS, stopped=False)

    def test_only_tangent_handoffs_flow(self):
        with patch.dict(os.environ, M1_SPEED_PROFILE='p2'):
            plan = plan_carry(self.cfg, 'tool', (.855, .5, 0.), SEAL)
        drive, arc = plan.segments[1:3]
        self.assertTrue(plan.continuous(1) and plan.continuous(2))
        for bad in (replace(drive, end=_base(_forward(drive.end, PIVOT+.001), drive.end[2])),
                    replace(drive, end=(*drive.end[:2], drive.end[2]+.001)),
                    replace(drive, start=(*drive.start[:2], drive.start[2]+.001))):
            self.assertFalse(replace(plan, segments=(bad, arc)).continuous(0))
        # A certified arc can be the terminal leg of a partial route.
        tracker = CarryTracker(replace(plan, segments=(arc,)), require_crossing=False)
        pose, proofs = arc.start, 0
        for i in range(1, 501):
            advice = tracker.update(pose, i*DT_NS, stopped=i == 1 or proofs >= 3)
            if advice.arrived:
                self.assertTrue(advice.request_stop)
                self.assertGreaterEqual(proofs, 3)
                break
            proofs += advice.request_stop
            pose = calibration_center(pose, advice.v, advice.w, .1)
        else:
            self.fail('arc did not stop at its terminal tangent')

    def four_item_times(self, seed, gap):
        # Only the far labels shuffle. Use the actual field generator in memory,
        # with no label-to-bay information passed to either planner.
        scene = world_document(dict(self.cfg, near_order=self.near_order), gap, seed, SIM)
        bays = {}
        for index in range(4):
            model = scene.find(f"world/model[@name='cargo_{index}']")
            label = model.findtext('.//albedo_map').split('/')[-1].split('.')[0]
            bays[label] = float(model.findtext('pose').split()[1])
        queue = ('tool', 'instrument', 'food', 'medicine')
        times = {}
        stock = []
        for profile in ('baseline', 'p1', 'p2', 'p3'):
            placed, routes = [], []
            with patch.dict(os.environ, M1_SPEED_PROFILE=profile):
                for i, category in enumerate(queue):
                    y = bays[category]
                    carry = plan_carry(self.cfg, category, (.855, y, 0.), SEAL, placed=placed, gap=gap)
                    routes.append((carry, tuple(_obstacles(self.cfg, gap, y, placed))))
                    placed.append(category)
                    if i+1 < len(queue):
                        back = plan_return(self.cfg, category, bays[queue[i+1]],
                                           (RETURN_STAGE_X, ZONES[category], 0.), placed=placed, gap=gap)
                        routes.append((back, tuple(_obstacles(self.cfg, gap, None, placed))))
            self.assertEqual(len(routes), 7)
            if profile == 'baseline':
                stock = [p for p, _ in routes]
            steps = 0
            for original, (plan, obs) in zip(stock, routes, strict=True):
                self.assertEqual((plan.poses[0], plan.goal), (original.poses[0], original.goal))
                self.assertEqual(plan.minimum_gap_m, min(s.minimum_gap_m for s in plan.segments))
                self.assertTrue(all(s.minimum_gap_m > reserve_for_speed(s.v_cap)
                                    for s in plan.segments))
                if profile in ('p2', 'p3'):
                    self.assertTrue(any(s.kind == 'arc' for s in plan.segments))
                    if profile == 'p2':
                        self.assertIn('rail_band', dict(plan.arc_rejections).values())
                    elif plan.returning:
                        self.assertEqual(plan.segments[2].kind, 'arc')  # east, axle x=4.12
                        self.assertEqual(plan.segments[2].v_cap, .075)
                    else:
                        self.assertTrue(any(s.kind == 'turn' and s.v_cap == .048 for s in plan.segments))
                    for index, _ in plan.arc_rejections:
                        self.assertEqual(plan.segments[index].kind, 'turn')
                        self.assertEqual(plan.segments[index].start, original.segments[index].start)
                        self.assertEqual(plan.segments[index].end, original.segments[index].end)
                else:
                    self.assertEqual(plan.poses, original.poses)
                steps += self.follow(plan, obstacles=obs)
            times[profile] = steps*DT_NS/1e9
        return times

    def test_four_item_closed_loop(self):
        report = SIM.parents[1]/'docs/validation/rack-localization/local/deliver-all-4items-s7-g100.json'
        measured = json.loads(report.read_text(encoding='utf-8'))['delivery_all']['total_sim_elapsed_s']
        for seed, gap in ((7, 1.), (23, .85)):
            with self.subTest(seed=seed, gap=gap):
                seconds = self.four_item_times(seed, gap)
                self.assertEqual([seconds[k] for k in ('baseline', 'p1', 'p2')],
                                 [2521.5, 2316.9, 2245.4])
                # Hold the stock non-navigation time and model residual fixed.
                fixed = measured-seconds['baseline']
                self.assertGreater(fixed, 0.)
                self.assertLess(fixed+seconds['p2'], .98*(fixed+seconds['p1']))
                self.assertLess(fixed+seconds['p2'], .92*measured)
                self.assertLess(fixed+seconds['p3'], min(2300., .80*measured))
                # Also carry forward the larger residual from the measured P2 run.
                self.assertLess(2709.982-seconds['p2']+seconds['p3'], min(2300., .80*measured))

    def test_stowed_turn_envelope_and_loaded_rejection(self):
        with patch.dict(os.environ, M1_SPEED_PROFILE='p1'):
            loaded = plan_carry(self.cfg, 'tool', (.855, -.5, 0.), SEAL)
            stowed = plan_search_transit(self.cfg, 'tool', (.58, -.5, 0.), .5)
        self.assertLess(STOW_TURN_RADIUS, LOAD_TURN_RADIUS)
        self.assertEqual(stowed.turn_radius, STOW_TURN_RADIUS)
        self.assertEqual(loaded.turn_radius, TURN_RADIUS)

        def pose(dx, yaw):
            return 1.+PIVOT+dx-PIVOT*cos(yaw), -PIVOT*sin(yaw), yaw

        leg = Segment('turn', pose(0., 0.), pose(0., .8))
        empty, full = [CarryTracker(replace(p, segments=(leg,))) for p in (stowed, loaded)]
        speeds = []
        for tracker in (empty, full):
            speeds.append(tracker.update(leg.start, DT_NS, stopped=True).w)
            tracker.update(pose(.0048, 0.), 2*DT_NS, stopped=False)
        self.assertGreater(*speeds)
        # 9.6 mm pivot drift and 9.8 mrad of overshoot fit only STOW.
        empty.update(pose(.0096, -.0098), 3*DT_NS, stopped=False)
        with self.assertRaisesRegex(ValueError, 'carry_turn_bound'):
            full.update(pose(.0096, -.0098), 3*DT_NS, stopped=False)

    def test_fast_pose_jump_uses_certified_cap_and_latches(self):
        with patch.dict(os.environ, M1_SPEED_PROFILE='p1'):
            plan = plan_carry(self.cfg, 'tool', (.855, -.5, 0.), SEAL)
        drive = next(s for s in plan.segments if s.v_cap == LOAD_DRIVE_SPEED)
        x, y, yaw = drive.start

        def pose(dx):
            return x+dx*cos(yaw), y+dx*sin(yaw), yaw

        tracker = CarryTracker(replace(plan, segments=(drive,)))
        tracker.update(pose(0.), DT_NS, stopped=True)
        tracker.update(pose(.0055), 2*DT_NS, stopped=False)
        for dx in (.012, .0095):
            with self.assertRaisesRegex(ValueError, 'carry_pose_jump'):
                tracker.update(pose(dx), 3*DT_NS, stopped=False)

        stock = CarryTracker(replace(plan, segments=(replace(drive, v_cap=MAX_SPEED),),
                                     speed_profile='baseline'))
        stock.update(pose(0.), DT_NS, stopped=True)
        with self.assertRaisesRegex(ValueError, 'carry_pose_jump'):
            stock.update(pose(.0055), 2*DT_NS, stopped=False)

    def test_premature_stop_and_feedback_loss_latch(self):
        plan = plan_carry(self.cfg, 'tool', (.855, .5, 0.), SEAL)
        start = plan.poses[0]
        tracker = CarryTracker(plan)
        for step in range(1, 11):
            command = tracker.update(start, step*DT_NS, stopped=True)
            self.assertFalse(command.arrived or command.crossed)
            self.assertEqual(command.segment, 0)
        with self.assertRaisesRegex(ValueError, 'stalled'):
            tracker.update(start, 11*DT_NS, stopped=True)
        tracker = CarryTracker(plan)
        tracker.update(start, DT_NS, stopped=True)
        for stamp in (4*DT_NS, 2*DT_NS):
            with self.assertRaisesRegex(ValueError, 'feedback_gap'):
                tracker.update(start, stamp, stopped=True)


if __name__ == '__main__':
    unittest.main()
