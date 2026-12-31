"""One stock M1 pick and placement. No drive commands or simulator truth.

Attach to a single-threaded ROS 2 supervisor and call tick() every cycle.
The supervisor owns base stop/revocation, visual identity, obstacle checks
and station observations. A Bool edge can veto a carry, never certify it.
"""
from dataclasses import dataclass
import math
from time import monotonic_ns, time_ns

import numpy as np


MS = 1_000_000
ARM = tuple(f'arm_{i}_joint' for i in range(1, 5))
WHEELS = tuple(f'{end}_{side}_wheel_joint' for side in ('left', 'right')
               for end in ('front', 'rear'))
LOWER, UPPER = (-3.14, -1.5, -1.5, -1.7), (3.14, 1.5, 1.4, 1.97)
# The proven stock poses in src/training_control/src/pickup.cpp.
STOW = (-1.57, -.6, 0., 0.)
APPROACH = (0., .64069, -.47239, 1.40250)
CONTACT = (0., .82612, -.30621, 1.05089)
LIFT = (0., .62135, -.60034, 1.54979)
ZONES = dict(food=1.35, tool=.45, instrument=-.45, medicine=-1.35)
FRONT_ROWS = (1.5, .5, -.5, -1.5)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


@dataclass(frozen=True)
class Station:
    """A fresh stopped observation. Base in map, floor and picked box in base."""
    stamp_ns: int
    base_xyyaw: tuple
    floor_z: float
    box_xyyaw: tuple | None = None


def fit_floor(points):
    """Fit a level support patch around the tip from measured base-frame XYZ.

    Caller selects an unobstructed patch on the station floor. Do not discard
    outliers or infer support underneath an unknown object from free space.
    """
    xyz = np.asarray(points, dtype=float)
    require(xyz.ndim == 2 and xyz.shape[1] == 3 and len(xyz) >= 30
            and np.isfinite(xyz).all(), 'missing_floor_points')
    x, y, z = xyz.T
    design = np.column_stack((x-.445, y, np.ones(len(z))))
    plane, _, rank, _ = np.linalg.lstsq(design, z, rcond=None)
    require(rank == 3 and x.min() < .345 and x.max() > .545 and y.min() < -.10
            and y.max() > .10 and np.linalg.norm(plane[:2]) <= .005
            and np.max(abs(z - design @ plane)) <= .001 and abs(plane[2]) <= .01,
            'unverified_floor_plane')
    return float(plane[2])


def _yaw(a):
    c, s = math.cos(a), math.sin(a)
    return np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))


def tip(q):
    """Measured suction_tip origin and rotation from platform.xacro (P16 FK)."""
    require(len(q) == 4 and all(lo <= v <= hi for lo, v, hi in zip(LOWER, q, UPPER)),
            'arm_limit')
    a, b, c, d = q
    pitch = b+c+d
    cp, sp = math.cos(pitch), math.sin(pitch)
    radius = .024*math.cos(b)+.128*math.sin(b)+.124*math.cos(b+c)+.12*cp
    z = .3195-.024*math.sin(b)+.128*math.cos(b)-.124*math.sin(b+c)-.12*sp
    return (np.array((.227+radius*math.cos(a), radius*math.sin(a), z)),
            _yaw(a) @ np.array(((cp, 0., sp), (0., 1., 0.), (-sp, 0., cp))))


def attachment_at(station, q):
    """Rigid box relative to the cup, reported in base axes at pickup."""
    center, normal = tip(q)
    x, y, yaw = station.box_xyyaw
    dx, dy = x-center[0], y-center[1]
    gap = center[2]-station.floor_z-.20
    require(abs(x-.445) <= .008 and abs(y) <= .008 and math.isfinite(yaw),
            'outside_pick_window')
    # Match SuctionSystem::can_seal for a level cube. The cup normal is
    # suction_tip +X. The 29 mm pad must be entirely within the top face.
    local = _yaw(-yaw) @ (-dx, -dy, 0.)
    require(max(abs(local[:2])) <= .10-.029 and .001 <= gap <= .013
            and normal[2, 0] < -.98 and abs(dx)+abs(dy) <= .071, 'outside_seal_window')
    return float(dx), float(dy), float(gap), float(yaw)


def observed_pick_slot(station):
    """Check the observed center against unlabelled stock front stations."""
    x, y, heading = station.base_xyyaw
    bx, by, _ = station.box_xyyaw
    cx, cy, _ = _yaw(heading) @ (bx, by, 0.)
    source_y = min(FRONT_ROWS, key=lambda slot: abs(y+cy-slot))
    require(math.hypot(x+cx-1.3, y+cy-source_y) <= .015, 'wrong_pick_observation')
    require(math.hypot(x-(1.3-.445), y-source_y) <= .025 and abs(heading) <= .05,
            'wrong_pick_station')
    return source_y


def box_bottom(attachment, pick_q, q):
    """Predict the four bottom corners and orientation under the rigid grip."""
    dx, dy, gap, yaw = attachment
    tip_now, rotation = tip(q)
    relative = rotation @ tip(pick_q)[1].T
    box = relative @ _yaw(yaw)
    require(box[2, 2] > .999, 'unsafe_box_tilt')
    offsets = np.array([(a, b, 0.) for a in (-.10, .10) for b in (-.10, .10)])
    bottom = offsets @ _yaw(yaw).T + (dx, dy, -.20-gap)
    return bottom @ relative.T + tip_now, box


def release_margin(category, station, attachment, pick_q, q):
    """Pre-release geometric check, not a post-release landing verdict."""
    x, y, heading = station.base_xyyaw
    corners, orientation = box_bottom(attachment, pick_q, q)
    box = _yaw(heading) @ orientation
    require(abs(math.remainder(math.atan2(box[1, 0], box[0, 0]), math.pi/2)) <= .05,
            'unsafe_box_orientation')
    require(np.max(abs(corners[:, 2]-station.floor_z)) <= .002, 'unsupported_box_bottom')
    world = corners @ _yaw(heading).T + (x, y, 0.)
    margin = .15 - float(np.max(abs(world[:, :2] - (4.85, ZONES[category]))))
    require(margin > .01, 'insufficient_zone_margin')
    return margin


def distance(a, b):
    return max(abs(x-y) for x, y in zip(a, b, strict=True))


class Manipulation:
    """Explicitly opt in to arm/suction control. One attempt, faults latch."""

    def __init__(self, node, stop, record, *, execute=False, category='tool', velocity_owner=None):
        require(category in ZONES, 'unsupported_category')
        self.node, self.stop, self.record = node, stop, record
        self.category, self.execute = category, execute is True
        self.stage = 'idle'
        self.fault_reason = self.attachment = self.release_ns = None
        self.sealed = self.publisher_sequence = self.handle = None
        self.sequence = self.seal_source_ns = 0
        self.stamp = self.receipt = self.quiet = self.quiet_count = 0
        self.sources = {}
        if not self.execute:
            return
        from control_msgs.action import FollowJointTrajectory
        from rclpy.action import ActionClient
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Bool
        from std_srvs.srv import SetBool

        require(node.get_parameter('use_sim_time').value is True, 'simulation_clock_required')
        self.owner = velocity_owner or node.get_name()
        self.arm = ActionClient(node, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory')
        self.suction = node.create_client(SetBool, '/suction/set')
        node.create_subscription(JointState, '/joint_states', self._joint, qos_profile_sensor_data)
        node.create_subscription(Bool, '/suction/sealed', self._seal,
                                 QoSProfile(depth=16, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def _now(self):
        return self.node.get_clock().now().nanoseconds

    def _healthy(self):
        # Pin the sole stock publishers. A transient-local Bool has no
        # heartbeat; disappearance or replacement invalidates its last value.
        for topic, owner in (('/joint_states', 'joint_state_broadcaster'),
                             ('/suction/sealed', 'training_suction'), ('/clock', 'ros_gz_bridge'),
                             ('/base_controller/cmd_vel', self.owner)):
            rows = self.node.get_publishers_info_by_topic(topic)
            if not rows and topic == '/base_controller/cmd_vel':
                continue
            if len(rows) != 1 or (rows[0].node_namespace, rows[0].node_name) != ('/', owner):
                return False
            gid = bytes(rows[0].endpoint_gid)
            if not any(gid) or self.sources.setdefault(topic, gid) != gid:
                return False
        return (self.stamp > 0 and -20*MS <= self._now()-self.stamp <= 120*MS
                and monotonic_ns()-self.receipt <= 120*MS and self.sealed is not None)

    def ready(self):
        return (self.execute and self.stage in ('idle', 'carrying') and self._healthy()
                and self.quiet_count >= 3 and self.stamp-self.quiet >= 120*MS
                and self.arm.server_is_ready() and self.suction.service_is_ready()
                and self.sealed == (self.stage == 'carrying') and self.speed <= .02)

    def _joint(self, msg):
        if self.stage == 'fault':
            return
        try:
            require(len(set(msg.name)) == len(msg.name) == len(msg.position) == len(msg.velocity),
                    'malformed_joint_state')
            indices = [msg.name.index(k) for k in ARM + WHEELS]
            pos, vel = (tuple(values[i] for i in indices) for values in (msg.position, msg.velocity))
            require(all(map(math.isfinite, pos+vel)), 'nonfinite_joint_state')
            t = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
            continuous = 0 < t-self.stamp <= 120*MS
            stopped = max(map(abs, vel[4:])) <= .12
            self.quiet_count = self.quiet_count+1 if stopped and continuous else int(stopped)
            if self.quiet_count <= 1:
                self.quiet = t
            self.stamp, self.receipt = t, monotonic_ns()
            self.q, self.wheels = pos[:4], pos[4:]
            self.speed = max(map(abs, vel[:4]))
            if self.stage in ('idle', 'retracted', 'stowed'):
                return
            tip(self.q)
            require(continuous and self.speed <= .6, 'arm_feedback_gap_or_overspeed')
            if self.stage == 'carrying':
                require(distance(self.q, LIFT) <= .005 and self.speed <= .02, 'lost_lift_hold')
            else:
                require(stopped and .07*distance(self.wheels, self.parked) <= .002, 'base_stop_lost')
                if self.stage in ('attaching', 'releasing'):
                    require(distance(self.q, CONTACT) <= .002 and self.speed <= .01, 'contact_lost')
                elif self.stage != 'clearing':
                    delta = np.subtract(self.target, self.origin)
                    span = delta @ delta
                    u = np.clip((self.q-self.origin) @ delta / span, 0., 1.) if span else 0.
                    require(distance(self.q, self.origin+u*delta) <= .04, 'arm_unexpected_path')
                if self.stage in ('lifting', 'lowering'):
                    corners, _ = box_bottom(self.attachment, self.pick_q, self.q)
                    require(min(corners[:, 2])-self.station.floor_z >= -.002,
                            'payload_below_support')
                    if self.stage == 'lifting' and (distance(self.q, LIFT) > .005 or self.speed > .02):
                        self.held_since = None
        except (ValueError, IndexError) as exc:
            self.cancel(str(exc))

    def _seal(self, msg, info):
        if self.stage == 'fault':
            return
        # Jazzy Cyclone DDS does not expose publication_sequence_number.
        # Keep our own edge counter and check DDS numbering as well when present.
        number = info.get('publication_sequence_number')
        published = info.get('source_timestamp')
        if (type(published) is not int or not self.seal_source_ns < published <= time_ns()
                or self.sealed == msg.data or (self.publisher_sequence is not None
                                              and number != self.publisher_sequence+1)):
            self.cancel('missing_or_repeated_seal_event')
            return
        self.sequence += 1
        self.seal_source_ns, self.publisher_sequence, self.sealed = published, number, msg.data
        if self.stage == 'idle' and not self.sealed:
            return
        expected = 'attaching' if self.sealed else 'releasing'
        if self.stage != expected or published < self.request_ns:
            self.cancel('unexpected_seal_or_payload_loss')
            return
        if not self.sealed:
            self.release_ns = self._now()
        self.record('arm_seal_edge', sealed=self.sealed, sequence=self.sequence, stamp=self._now())

    def cancel(self, reason='cancelled'):
        if self.stage in ('fault', 'retracted'):
            return
        self.stage, self.fault_reason = 'fault', reason
        try:
            self.stop(reason)
        finally:
            if self.handle is not None:
                self.handle.cancel_goal_async()
            self.record('arm_fault', reason=reason, sealed=self.sealed)
        # Never turn suction off on a timeout or uncertain load.

    def _accept(self, future):
        try:
            handle = future.result()
            require(handle.accepted, 'trajectory_rejected')
            if self.stage == 'fault':
                handle.cancel_goal_async()
            else:
                self.handle = handle
                self.result = handle.get_result_async()
        except Exception as exc:
            self.cancel(str(exc))

    def _enter(self, stage, seconds):
        self.stage = stage
        self.deadline = monotonic_ns()+int(seconds*1e9)
        self.record('arm_stage', stage=stage, joint_stamp=self.stamp, joints=self.q)

    def _move(self, stage, target):
        from control_msgs.action import FollowJointTrajectory
        from rclpy.duration import Duration
        from trajectory_msgs.msg import JointTrajectoryPoint

        tip(target)
        # One cubic segment, zero end velocities. Peak speed <= .35 rad/s.
        seconds = max(1., 1.5*distance(self.q, target)/.35)
        point = JointTrajectoryPoint(positions=list(target), velocities=[0.]*4,
                                     time_from_start=Duration(seconds=seconds).to_msg())
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(ARM)
        goal.trajectory.points = [point]
        self.target, self.origin = target, np.asarray(self.q)
        self.result = self.handle = self.completed_after = self.held_since = None
        self._enter(stage, seconds+8.)
        self.accept_before = monotonic_ns()+3_000*MS
        self.arm.send_goal_async(goal).add_done_callback(self._accept)

    def _switch(self, stage, enabled):
        from std_srvs.srv import SetBool

        self._enter(stage, 3. if enabled else 2.)
        self.baseline, self.request_ns = self.sequence, time_ns()
        self.ack_before = monotonic_ns()+2_000*MS
        self.response = self.suction.call_async(SetBool.Request(data=enabled))

    def _station(self, station, stage):
        require(self.stage == stage and self.ready(), 'arm_not_ready')
        require(type(station.stamp_ns) is int and self.quiet <= station.stamp_ns
                and 0 <= self._now()-station.stamp_ns <= 120*MS, 'stale_station')
        require(len(station.base_xyyaw) == 3 and all(map(math.isfinite, station.base_xyyaw))
                and abs(station.floor_z) <= .01, 'invalid_station')
        self.parked, self.station = self.wheels, station

    def start_pick(self, station):
        try:
            self._station(station, 'idle')
            require(min(distance(self.q, p) for p in (STOW, (0.,)*4, APPROACH)) <= .02,
                    'unexpected_arm_start')
            attachment_at(station, CONTACT)
            observed_pick_slot(station)
            self._switch('clearing', False)
        except Exception as exc:
            self.cancel(str(exc))

    def start_place(self, station):
        try:
            self._station(station, 'carrying')
            release_margin(self.category, station, self.attachment, self.pick_q, CONTACT)
            self._move('lowering', CONTACT)
        except Exception as exc:
            self.cancel(str(exc))

    def start_stow(self):
        try:
            require(self.execute and self.stage == 'retracted' and self.sealed is False
                    and self._healthy() and self.arm.server_is_ready(),
                    'arm_not_retracted_for_stow')
            self.parked = self.wheels
            self._move('stowing', STOW)
        except Exception as exc:
            self.stage = 'stowing'
            self.cancel(str(exc))

    def reset_for_next(self, category):
        require(category in ZONES and self.stage in ('retracted', 'stowed') and self.sealed is False
                and self.q is not None and distance(self.q, STOW) <= .01,
                'arm_cannot_reset_for_next')
        self.category = category
        self.stage = 'idle'
        self.fault_reason = None
        self.station = self.attachment = self.pick_q = self.parked = None
        self.target = self.origin = self.result = self.handle = None
        self.completed_after = self.held_since = self.response = None
        self.quiet = self.stamp

    def _joint_confirmed(self):
        from action_msgs.msg import GoalStatus
        from control_msgs.action import FollowJointTrajectory

        if self.result is None:
            require(monotonic_ns() < self.accept_before, 'trajectory_acceptance_timeout')
            return False
        if not self.result.done():
            return False
        if self.completed_after is None:
            result = self.result.result()
            require(result.status == GoalStatus.STATUS_SUCCEEDED and
                    result.result.error_code == FollowJointTrajectory.Result.SUCCESSFUL,
                    'trajectory_failed')
            self.completed_after = self.stamp
            self.handle = None
        tight = self.target == CONTACT
        settled = (self.stamp > self.completed_after and distance(self.q, self.target)
                   <= (.002 if tight else .005) and self.speed <= (.01 if tight else .02))
        if not settled or self.stage != 'lifting':
            self.held_since = None
            return settled
        corners, _ = box_bottom(self.attachment, self.pick_q, self.q)
        require(min(corners[:, 2])-self.station.floor_z >= .060, 'insufficient_lift_height')
        self.held_since = self.held_since or self.stamp
        return self.stamp-self.held_since >= 100*MS

    def _step(self):
        require(self._healthy(), 'feedback_stale_or_owner_changed')
        if self.stage == 'carrying':
            return
        require(monotonic_ns() < self.deadline, 'timeout_'+self.stage)
        if self.stage in ('clearing', 'attaching', 'releasing'):
            if not self.response.done():
                require(monotonic_ns() < self.ack_before, 'suction_ack_timeout')
                return
            require(self.response.result().success, 'suction_rejected')
            if self.stage == 'clearing':
                self._move('approaching', APPROACH)
            elif self.sequence > self.baseline:
                if self.stage == 'attaching':
                    self.pick_q = self.q
                    self.attachment = attachment_at(self.station, self.pick_q)
                    self._move('lifting', LIFT)
                else:
                    self._move('retracting', APPROACH)
        elif self._joint_confirmed():
            if self.stage == 'approaching':
                self._move('descending', CONTACT)
            elif self.stage == 'descending':
                attachment_at(self.station, self.q)
                self._switch('attaching', True)
            elif self.stage == 'lifting':
                self._enter('carrying', 0.)
            elif self.stage == 'lowering':
                margin = release_margin(self.category, self.station, self.attachment,
                                        self.pick_q, self.q)
                self.record('arm_release_margin', margin_m=margin)
                self._switch('releasing', False)
            elif self.stage == 'retracting':
                self._enter('retracted', 0.)
            elif self.stage == 'stowing':
                self._enter('stowed', 0.)

    def tick(self):
        if self.stage not in ('idle', 'fault', 'retracted', 'stowed'):
            try:
                self._step()
            except Exception as exc:
                self.cancel(str(exc))
        return self.stage
