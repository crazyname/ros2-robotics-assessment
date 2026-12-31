"""Run one surveyed stock carry plan through the existing M1 velocity owner."""
from math import isfinite
from time import monotonic, monotonic_ns

from m1_carry import (CarryPlan, CarryTracker, RETURN_STAGE_X, Segment, plan_carry,
                      plan_return, plan_search_transit)
from m1_loaded_scan import check_loaded_scan
from m1_manipulation import LIFT, ZONES, distance
from m1_manipulation_floor import carry_tilt, measure_floor
from m1_navigation import MAX_SPEED, MAX_TURN, clip, require, scan_stop_distance, stowed, wrap

MS = 1_000_000


class LegTiming:
    """Account for motion and stop proofs using the supervisor's /clock."""

    def __init__(self, plan, sim):
        self.rows = [dict(segment=i, kind=leg.kind, minimum_gap_m=leg.minimum_gap_m,
                          v_cap=leg.v_cap, drive_sim_ns=0, turn_sim_ns=0, stop_proof_sim_ns=0)
                     for i, leg in enumerate(plan.segments)]
        if plan.speed_profile in ('p2', 'p3'):
            for row, leg in zip(self.rows, plan.segments, strict=True):
                row['arc_sim_ns'] = 0
                if leg.kind == 'arc':
                    row.update(center=leg.center, radius=leg.radius, direction=leg.direction,
                               start_angle=leg.start_angle, end_angle=leg.end_angle)
            for index, reason in plan.arc_rejections:
                self.rows[index]['arc_rejection'] = reason
        self.sim, self.segment, self.phase = sim, 0, 'stop_proof_sim_ns'

    def mark(self, sim, segment, *, stopping):
        self.rows[self.segment][self.phase] += sim-self.sim
        self.sim, self.segment = sim, segment
        self.phase = 'stop_proof_sim_ns' if stopping else self.rows[segment]['kind']+'_sim_ns'


class Transport:
    def __init__(self, node, cfg, *, placed=()):
        self.node, self.arm = node, node.arm_task
        require(node.local_mode in ('deliver', 'deliver_all') and node.summary.get('lift_confirmed')
                and node.zero and node.passive_motion is None and node.camera_holding
                and node.docking is None and node.local_phase is None and self.arm.ready(),
                'unqualified_carry_entry')
        self.hold()
        gap = float(node.summary.get('bar_gap', cfg['bar_gap']))
        self.plan = plan_carry(cfg, self.arm.category, self.arm.station.base_xyyaw,
                               self.arm.attachment, placed=placed, gap=gap)
        self.tracker = CarryTracker(self.plan)
        self.timing = LegTiming(self.plan, node.sim)
        self.moving = False
        self.command = self.last = self.scan_stamp = None
        self.ranges = {}
        self.after = node.pair[0]
        self.braking = True
        node.record('carry_plan', category=self.plan.category, poses=self.plan.poses,
                    minimum_gap_m=self.plan.minimum_gap_m, rail_x=self.plan.rail_x,
                    speed_profile=self.plan.speed_profile)

    def hold(self):
        a = self.arm
        require(self.node.sealed is True and a.sealed is True and a.stage == 'carrying'
                and distance(a.q, LIFT) <= .005 and a.speed <= .02
                and monotonic_ns()-a.receipt < 120*MS
                and -20*MS <= self.node.sim-a.stamp < 120*MS, 'lost_carry_hold')

    def scan(self, stamp, ranges):
        # Immediate veto even before the corresponding localization arrives.
        check_loaded_scan(self.node.pair[2], ranges, self.plan, segment=self.tracker.segment)
        self.ranges[stamp] = tuple(ranges)
        if len(self.ranges) > 4:
            del self.ranges[min(self.ranges)]

    def withdraw(self, stamp, reason):
        n = self.node
        self.command = None
        self.tracker.withdraw()
        if n.zero is None:
            n.begin_stop()
        self.braking = True
        self.after = stamp
        self.timing.mark(n.sim, self.tracker.segment, stopping=True)
        n.record('carry_withdrawal', stamp=stamp, reason=reason)

    def verify(self, v, w):
        n = self.node
        self.hold()
        linear, cap = self.tracker.command_limits(n.pair[2][0])
        require(self.moving and n.local_mode in ('deliver', 'deliver_all') and n.arm_task is self.arm
                and not self.braking and n.zero is None and n.docking is None
                and n.rack_search and n.passive_odom and n.rack_advance is None
                and self.command == (n.pair[0], v, w) and self.scan_stamp == n.pair[0]
                and 0. <= v <= linear and abs(w) <= MAX_TURN
                and v+self.plan.turn_radius*abs(w) <= cap+1e-10
                and self.arm.tick() == 'carrying', 'unbound_carry_command')
        self.command = None

    def step(self):
        n = self.node
        stamp, _, pose = n.pair
        now = monotonic_ns()
        if n.zero and now-n.last_write >= 50*MS:
            n.write()
        if not n.zero and now-n.last_write >= 180*MS:
            self.withdraw(stamp, 'command_gap')
        if stamp <= self.after or stamp == self.last or stamp not in self.ranges:
            return False
        if not n.rack_probe.current(stamp, now+4*MS):
            self.withdraw(stamp, 'expired_wall')
            return False
        passive = n.passive_match()
        if passive is None or not n.passive_fresh(passive, now+4*MS):
            self.withdraw(stamp, 'stale_passive_odom')
            return False
        self.last = stamp
        segment = self.tracker.segment
        nearest = check_loaded_scan(pose, self.ranges[stamp], self.plan, segment=segment)
        near_wall = abs(pose[1]) > .6 or pose[0] < 1.4 or pose[0] > 4.6
        slope = carry_tilt(n.rack_probe.clouds[stamp], outer=near_wall)
        self.scan_stamp = stamp
        stopped = bool(n.zero and n.zero['limited_ns'] and len(n.still) >= 3
                       and n.still[-1]-n.still[0] >= 120*MS and n.sim >= n.still[-1]
                       and stamp > n.zero['limited_ns'])
        if stopped and self.braking:
            n.record_stop()
            self.braking = False
        advice = self.tracker.update(pose, stamp, stopped=stopped)
        if not advice.request_stop and self.tracker.v_cap > self.plan.segments[segment].v_cap:
            # A P3 tangent may raise the budget before the next scan arrives.
            check_loaded_scan(pose, self.ranges[stamp], self.plan, segment=advice.segment)
        n.record('carry_step', stamp=stamp, pose=pose, segment=advice.segment,
                 crossed=advice.crossed, stopped=stopped, nearest_m=nearest, slope=slope)
        if advice.arrived:
            require(stopped and advice.crossed, 'unconfirmed_delivery_stop')
            self.timing.mark(n.sim, segment, stopping=True)
            return True
        if advice.request_stop:
            if n.zero is None:
                n.begin_stop()
                self.braking = True
        elif not self.braking:
            passive = n.passive_match()
            if passive is None or not n.passive_fresh(passive, monotonic_ns()+4*MS):
                self.withdraw(stamp, 'stale_passive_odom')
                return False
            n.zero = None
            self.command = stamp, advice.v, advice.w
            n.write(advice.v, advice.w, passive_deadline=n.last_write+200*MS)
        self.timing.mark(n.sim, self.tracker.segment,
                         stopping=self.braking or (advice.request_stop and advice.segment == segment))
        return False

    def place(self):
        n, arm = self.node, self.arm
        stamp, _, pose = n.pair
        require(n.rack_probe.current(stamp, monotonic_ns()) and n.exclusive()
                and arm.ready() and n.zero and n.passive_motion is None, 'invalid_place_handoff')
        floor = measure_floor(n.rack_probe.clouds[stamp], outer=abs(pose[1]) > 1.)
        n.record('carry_arrived', stamp=stamp, pose=pose, floor_z=floor.floor_z)
        n.summary.update(rail_crossed=True, delivery_pose=pose)
        arm.start_place(floor.station(pose))

        def released():
            if monotonic_ns()-n.last_write >= 50*MS:
                n.write()
            stage = arm.tick()
            require(stage != 'fault', 'place_fault:'+str(arm.fault_reason))
            return stage == 'retracted' and arm.sealed is False and n.sealed is False

        n.wait_for(released, 30., 'place_timeout', require_pair=False)
        end = n.sim
        n.record('place_retracted', stamp=end, category=arm.category)
        n.wait_for(lambda: released() and n.sim-end >= 1000*MS, 4., 'settle_timeout',
                   require_pair=False)
        n.summary.update(released_pending_audit=True)

    def run(self):
        n = self.node
        started = n.sim
        try:
            n.summary.update(scope='stock_single_tool_delivery')
            n.rack_deadline = monotonic()+480.
            self.moving = True
            n.camera_holding = False
            def monitor():
                # A rejected pair always withdraws the command first.
                # Only a confirmed stop and a fresh fix can resume motion.
                n.guard(require_pair=not (self.braking and n.zero and n.passive_motion is None))

            n.wait_for(self.step, 480., 'carry_timeout', camera_monitor=monitor)
            arrived = n.sim
            n.camera_holding = True
            self.moving = False
            self.place()
            self.carry_sim_ns = arrived-started
            self.place_sim_ns = n.sim-arrived
        except BaseException:
            n.write()
            self.arm.cancel('delivery_interrupted')
            raise
        finally:
            n.write()
            n.rack_deadline = None

    def item_timing(self, search_sim_ns, dock_sim_ns):
        return dict(speed_profile=self.plan.speed_profile,
                    phase_sim_ns={'search_observe': search_sim_ns, 'dock_pick': dock_sim_ns,
                                  'carry': self.carry_sim_ns, 'place_stow': self.place_sim_ns,
                                  'withdrawal': 0, 'return': 0},
                    carry_segments=self.timing.rows, return_segments=[])


class StowedTransit:
    """Move stowed between unlabeled west-aisle observation bays via CarryTracker."""

    def __init__(self, node, cfg, target_y, *, placed=()):
        self.node = node
        stamp, _, pose = node.pair
        require(node.local_mode in ('search', 'dock', 'pick', 'deliver', 'deliver_all')
                and node.zero and node.passive_motion is None and node.camera_holding
                and node.docking is None and node.arm_task is None
                and node.rack_probe.current(stamp, monotonic_ns()),
                'unqualified_search_transit_entry')
        self.hold()
        self.plan = plan_search_transit(cfg, node.target_class, pose, target_y, placed=placed)
        self.tracker = CarryTracker(self.plan, require_crossing=False)
        self.timing = LegTiming(self.plan, node.sim)
        self.moving = False
        self.command = self.last = self.scan_stamp = None
        self.ranges = {}
        self.after = stamp
        self.braking = True
        node.record('search_transit_plan', target_y=target_y, poses=self.plan.poses,
                    minimum_gap_m=self.plan.minimum_gap_m, speed_profile=self.plan.speed_profile)

    def hold(self):
        n = self.node
        _, q, dq = n.recent('joint', monotonic_ns())
        require(n.sealed is False and stowed(q, dq), 'lost_stowed_hold')

    def scan(self, stamp, ranges):
        # scan_veto() in m1.py already enforces stowed 360-degree obstacle clearance.
        self.ranges[stamp] = min((r for r in ranges if isfinite(r)), default=float('inf'))
        if len(self.ranges) > 4:
            del self.ranges[min(self.ranges)]

    def withdraw(self, stamp, reason):
        n = self.node
        self.command = None
        self.tracker.withdraw()
        if n.zero is None:
            n.begin_stop()
        self.braking = True
        self.after = stamp
        self.timing.mark(n.sim, self.tracker.segment, stopping=True)
        n.record('search_transit_withdrawal', stamp=stamp, reason=reason)

    def verify(self, v, w):
        n = self.node
        self.hold()
        linear, cap = self.tracker.command_limits(n.pair[2][0])
        require(self.moving and n.arm_task is None and not self.braking
                and n.zero is None and n.docking is None and n.rack_search
                and n.passive_odom and n.rack_advance is None
                and self.command == (n.pair[0], v, w) and self.scan_stamp == n.pair[0]
                and 0. <= v <= linear and abs(w) <= MAX_TURN
                and v+self.plan.turn_radius*abs(w) <= cap+1e-10, 'unbound_search_transit_command')
        self.command = None

    def step(self):
        n = self.node
        stamp, _, pose = n.pair
        now = monotonic_ns()
        if n.zero and now-n.last_write >= 50*MS:
            n.write()
        if not n.zero and now-n.last_write >= 180*MS:
            self.withdraw(stamp, 'command_gap')
        if stamp <= self.after or stamp == self.last or stamp not in self.ranges:
            return False
        if not n.rack_probe.current(stamp, now+4*MS):
            self.withdraw(stamp, 'expired_wall')
            return False
        passive = n.passive_match()
        if passive is None or not n.passive_fresh(passive, now+4*MS):
            self.withdraw(stamp, 'stale_passive_odom')
            return False
        self.last = stamp
        nearest = self.ranges[stamp]
        if self.tracker.v_cap > MAX_SPEED:
            # A scan can arrive before the previous leg's stop confirmation.
            # Check the stopping budget for the leg that will use this fix.
            require(n.scans[stamp][1] > scan_stop_distance(self.tracker.v_cap), 'obstacle')
        self.scan_stamp = stamp
        stopped = bool(n.zero and n.zero['limited_ns'] and len(n.still) >= 3
                       and n.still[-1]-n.still[0] >= 120*MS and n.sim >= n.still[-1]
                       and stamp > n.zero['limited_ns'])
        if self.braking and not stopped and self.tracker.last is None:
            return False
        if stopped and self.braking:
            n.record_stop()
            self.braking = False
        segment = self.tracker.segment
        advice = self.tracker.update(pose, stamp, stopped=stopped)
        if not advice.request_stop and self.tracker.v_cap > self.plan.segments[segment].v_cap:
            require(n.scans[stamp][1] > scan_stop_distance(self.tracker.v_cap), 'obstacle')
        n.record('search_transit_step', stamp=stamp, pose=pose, segment=advice.segment,
                 stopped=stopped, nearest_m=nearest)
        if advice.arrived:
            require(stopped, 'unconfirmed_search_transit_stop')
            self.timing.mark(n.sim, segment, stopping=True)
            return True
        if advice.request_stop:
            if n.zero is None:
                n.begin_stop()
                self.braking = True
        elif not self.braking:
            passive = n.passive_match()
            if passive is None or not n.passive_fresh(passive, monotonic_ns()+4*MS):
                self.withdraw(stamp, 'stale_passive_odom')
                return False
            n.zero = None
            self.command = stamp, advice.v, advice.w
            n.write(advice.v, advice.w, passive_deadline=n.last_write+200*MS)
        self.timing.mark(n.sim, self.tracker.segment,
                         stopping=self.braking or (advice.request_stop and advice.segment == segment))
        return False

    def run(self):
        n = self.node
        try:
            n.rack_deadline = monotonic()+180.
            self.moving = True
            n.camera_holding = False

            def monitor():
                n.guard(require_pair=not (self.braking and n.zero and n.passive_motion is None))

            n.wait_for(self.step, 180., 'search_transit_timeout', camera_monitor=monitor)
            n.camera_holding = True
            self.moving = False
            proof = n.stop(renewing=True)
            n.wait_for(lambda: (n.pair[0] > proof['confirmed_ns']
                                and n.rack_probe.current(n.pair[0], monotonic_ns())),
                       5., 'search_transit_post_stop_fix', require_pair=False)
            return proof
        except BaseException:
            n.write()
            raise
        finally:
            n.write()
            n.rack_deadline = None


class Withdrawal:
    """Straight stowed reverse from a verified placement stop to RETURN_STAGE_X."""

    allow_reverse = True

    def __init__(self, node, cfg, category):
        self.node = node
        self.category = category
        self.zone_y = ZONES[category]
        stamp, _, pose = node.pair
        require(node.local_mode == 'deliver_all' and node.zero and node.passive_motion is None
                and node.camera_holding and node.docking is None and node.arm_task is None
                and node.rack_probe.current(stamp, monotonic_ns())
                and pose[0] > RETURN_STAGE_X + .05
                and abs(pose[1] - self.zone_y) <= .025 and abs(wrap(pose[2])) <= .025,
                'unqualified_withdrawal_entry')
        self.hold()
        gap = float(node.summary.get('bar_gap', cfg['bar_gap']))
        self.plan = CarryPlan(
            category,
            (Segment('drive', pose, (RETURN_STAGE_X, self.zone_y, 0.)),),
            minimum_gap_m=0.10,
            rail_gap_m=gap,
            rail_x=cfg['bar_x'],
            returning=True,
        )
        self.moving = False
        self.command = self.last = self.scan_stamp = None
        self.ranges = {}
        self.after = stamp
        self.braking = True
        self.waiting = False
        self.speed = self.turn = 0.
        node.record('withdrawal_plan', category=category, start=pose, target_x=RETURN_STAGE_X)

    def hold(self):
        n = self.node
        _, q, dq = n.recent('joint', monotonic_ns())
        require(n.sealed is False and stowed(q, dq), 'lost_withdrawal_stowed_hold')

    def scan(self, stamp, ranges):
        self.ranges[stamp] = min((r for r in ranges if isfinite(r)), default=float('inf'))
        if len(self.ranges) > 4:
            del self.ranges[min(self.ranges)]

    def withdraw(self, stamp, reason):
        n = self.node
        self.command = None
        if n.zero is None:
            n.begin_stop()
        self.braking = True
        self.speed = self.turn = 0.
        self.after = stamp
        n.record('withdrawal_interrupted', stamp=stamp, reason=reason)

    def verify(self, v, w):
        n = self.node
        self.hold()
        require(self.moving and n.arm_task is None and not self.braking
                and n.zero is None and n.docking is None and n.rack_search
                and n.passive_odom and n.rack_advance is None
                and self.command == (n.pair[0], v, w) and self.scan_stamp == n.pair[0]
                and -MAX_SPEED - 1e-10 <= v <= 0. and abs(w) <= MAX_TURN + 1e-10,
                'unbound_withdrawal_command')
        self.command = None

    def step(self):
        n = self.node
        stamp, _, pose = n.pair
        now = monotonic_ns()
        if n.zero and now-n.last_write >= 50*MS:
            n.write()
        if not n.zero and now-n.last_write >= 180*MS:
            self.withdraw(stamp, 'command_gap')
        if stamp <= self.after or stamp == self.last or stamp not in self.ranges:
            return False
        if not n.rack_probe.current(stamp, now+4*MS):
            self.withdraw(stamp, 'expired_wall')
            return False
        passive = n.passive_match()
        if passive is None or not n.passive_fresh(passive, now+4*MS):
            self.withdraw(stamp, 'stale_passive_odom')
            return False
        self.last = stamp
        self.scan_stamp = stamp
        stopped = bool(n.zero and n.zero['limited_ns'] and len(n.still) >= 3
                       and n.still[-1]-n.still[0] >= 120*MS and n.sim >= n.still[-1]
                       and stamp > n.zero['limited_ns'])
        if self.braking and not stopped:
            return False
        if stopped and self.braking:
            n.record_stop()
            self.braking = False
        remaining = pose[0] - RETURN_STAGE_X
        yaw_err = wrap(-pose[2])
        require(abs(pose[1] - self.zone_y) <= .025 and abs(yaw_err) <= .025
                and remaining >= -.009, 'withdrawal_out_of_corridor')
        reached = remaining <= .004 and abs(yaw_err) <= .015
        n.record('withdrawal_step', stamp=stamp, pose=pose, remaining_m=remaining, stopped=stopped)
        if reached:
            self.speed = self.turn = 0.
            if self.waiting and stopped:
                return True
            self.waiting = True
            if n.zero is None:
                n.begin_stop()
                self.braking = True
            return False
        v = -min(MAX_SPEED, max(.005, 1.5*remaining))
        w = clip(1.5*yaw_err, MAX_TURN*.5)
        if not self.braking:
            passive = n.passive_match()
            if passive is None or not n.passive_fresh(passive, monotonic_ns()+4*MS):
                self.withdraw(stamp, 'stale_passive_odom')
                return False
            n.zero = None
            self.command = stamp, v, w
            n.write(v, w, passive_deadline=n.last_write+200*MS)
        return False

    def run(self):
        n = self.node
        try:
            n.rack_deadline = monotonic()+90.
            self.moving = True
            n.camera_holding = False

            def monitor():
                n.guard(require_pair=not (self.braking and n.zero and n.passive_motion is None))

            n.wait_for(self.step, 90., 'withdrawal_timeout', camera_monitor=monitor)
            n.camera_holding = True
            self.moving = False
            proof = n.stop(renewing=True)
            n.wait_for(lambda: (n.pair[0] > proof['confirmed_ns']
                                and n.rack_probe.current(n.pair[0], monotonic_ns())),
                       5., 'withdrawal_post_stop_fix', require_pair=False)
            return proof
        except BaseException:
            n.write()
            raise
        finally:
            n.write()
            n.rack_deadline = None


class ReturnTransit(StowedTransit):
    """Stowed forward-only return from RETURN_STAGE_X back through the rail to next bay."""

    def __init__(self, node, cfg, category, view_y, *, placed):
        self.node = node
        stamp, _, pose = node.pair
        require(node.local_mode == 'deliver_all'
                and node.zero and node.passive_motion is None and node.camera_holding
                and node.docking is None and node.arm_task is None
                and node.rack_probe.current(stamp, monotonic_ns()),
                'unqualified_return_transit_entry')
        self.hold()
        gap = float(node.summary.get('bar_gap', cfg['bar_gap']))
        self.plan = plan_return(cfg, category, view_y, pose, placed=placed, gap=gap)
        self.tracker = CarryTracker(self.plan, require_crossing=True)
        self.timing = LegTiming(self.plan, node.sim)
        self.moving = False
        self.command = self.last = self.scan_stamp = None
        self.ranges = {}
        self.after = stamp
        self.braking = True
        node.record('return_transit_plan', category=category, view_y=view_y,
                    poses=self.plan.poses, minimum_gap_m=self.plan.minimum_gap_m,
                    rail_x=self.plan.rail_x, speed_profile=self.plan.speed_profile)

    def run(self):
        n = self.node
        try:
            n.rack_deadline = monotonic()+480.
            self.moving = True
            n.camera_holding = False

            def monitor():
                n.guard(require_pair=not (self.braking and n.zero and n.passive_motion is None))

            n.wait_for(self.step, 480., 'return_transit_timeout', camera_monitor=monitor)
            n.camera_holding = True
            self.moving = False
            proof = n.stop(renewing=True)
            n.wait_for(lambda: (n.pair[0] > proof['confirmed_ns']
                                and n.rack_probe.current(n.pair[0], monotonic_ns())),
                       5., 'return_transit_post_stop_fix', require_pair=False)
            self.timing.mark(n.sim, self.tracker.segment, stopping=True)
            return proof
        except BaseException:
            n.write()
            raise
        finally:
            n.write()
            n.rack_deadline = None
