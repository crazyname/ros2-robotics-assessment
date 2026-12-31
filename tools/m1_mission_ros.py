"""In-process ROS 2 handoff for a stock single-threaded M1 supervisor.

Construct after enabling use_sim_time. Call start() only in the isolated
simulation, spin the existing node, then close() before destroying it.
No ROS input can grant a velocity permit or assert a successful placement.
"""
from collections import deque
import json
from math import isfinite
from time import monotonic_ns

from geometry_msgs.msg import TwistStamped
from rclpy.clock import Clock, ClockType
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger

from m1_manipulation import Manipulation
from m1_mission import MissionTree

WHEELS = ('front_left_wheel_joint', 'rear_left_wheel_joint',
          'front_right_wheel_joint', 'rear_right_wheel_joint')
LIMITED = '/base_controller/cmd_vel_out'
JOINTS = '/joint_states'
WINDOW = 120_000_000


def _stamp(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


class StopWindow:
    """Require post-zero wheel feedback, including when a zero writer remains."""

    def __init__(self):
        self.limited, self.joints = deque(maxlen=4), deque(maxlen=4)
        self.first = self.samples = 0

    def observe(self, stamp, zero, *, wheels):
        series = self.joints if wheels else self.limited
        if (not zero or stamp <= 0 or
                (series and not 0 < stamp-series[-1][0] <= WINDOW)):
            self.joints.clear()
            self.limited.clear()
            self.first = self.samples = 0
            return
        if wheels:
            if not self.limited or (not self.samples and stamp <= self.limited[0][0]):
                return
            self.first = self.first or stamp
            self.samples += 1
        series.append((stamp, monotonic_ns()))

    def ready(self, now, observation):
        if self.samples < 3 or self.first > observation:
            return False
        rx = monotonic_ns()
        for series in (self.limited, self.joints):
            if not any(0 <= now-t < WINDOW and rx-r < WINDOW and
                       (series is self.limited or t-self.first >= WINDOW) for t, r in series):
                return False
        return True


class MissionBridge:
    """Single-use bridge. The caller supplies an in-process Base implementation."""

    def __init__(self, node, cfg, category, base, record, *, execute=False, placed=()):
        if not node.get_parameter('use_sim_time').value:
            raise ValueError('mission_requires_sim_time')
        self.node, self.execute = node, execute
        self.window, self.gids = StopWindow(), {}
        self.started = self.closed = False
        self.last_time = self.last_progress = self.last_report = 0
        self.last_state = None
        self.arm = Manipulation(node, base.stop, record, execute=execute, category=category)
        self.tree = MissionTree(cfg, category, base, self.arm, record,
                                stopped=self._stopped, placed=placed)
        self.status = node.create_publisher(
            String, '/m1/mission/status',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.cancel = node.create_service(Trigger, '/m1/mission/cancel', self._cancel)
        self.wheels = node.create_subscription(
            JointState, JOINTS, self._joints, qos_profile_sensor_data)
        self.output = node.create_subscription(
            TwistStamped, LIMITED, self._output, qos_profile_sensor_data)
        self.timer = node.create_timer(.01, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME),
                                       autostart=False)

    def _joints(self, msg):
        valid = (len(set(msg.name)) == len(msg.name) == len(msg.velocity)
                 and all(k in msg.name and abs(msg.velocity[msg.name.index(k)]) <= .12
                         for k in WHEELS))
        self.window.observe(_stamp(msg), valid, wheels=True)

    def _output(self, msg):
        v, w = msg.twist.linear, msg.twist.angular
        values = (v.x, v.y, v.z, w.x, w.y, w.z)
        valid = all(map(isfinite, values)) and sum(map(abs, values)) < 1e-8
        self.window.observe(_stamp(msg), valid, wheels=False)

    def _stopped(self, now, observation):
        if not self.window.ready(now, observation):
            return False
        for topic, owner in ((LIMITED, 'base_controller'), (JOINTS, 'joint_state_broadcaster')):
            pubs = self.node.get_publishers_info_by_topic(topic)
            if len(pubs) != 1 or (pubs[0].node_namespace, pubs[0].node_name) != ('/', owner):
                raise ValueError('unexpected_stop_feedback_source:' + topic)
            gid = bytes(pubs[0].endpoint_gid)
            if not any(gid) or gid != self.gids.setdefault(topic, gid):
                raise ValueError('stop_feedback_source_replaced:' + topic)
        return True

    def start(self):
        if self.execute is not True or self.started or self.closed:
            raise ValueError('mission_not_armed_or_already_started')
        if self.node.get_clock().now().nanoseconds <= 0:
            raise ValueError('mission_clock_not_ready')
        self.started = True
        self.timer.reset()

    def _cancel(self, request, response):
        response.success = self.started and not self.closed and self.tree.outcome is None
        if response.success:
            self.tick(cancel=True)
        response.message = self.tree.outcome or 'not_running'
        return response

    def tick(self, *, cancel=False, fault=None):
        if not self.started or self.closed or self.tree.outcome is not None:
            return
        now, rx = self.node.get_clock().now().nanoseconds, monotonic_ns()
        if now != self.last_time:
            self.last_time, self.last_progress = now, rx
        if rx-self.last_progress >= WINDOW:
            fault = fault or 'mission_clock_stalled'
        outcome = self.tree.tick(now, cancel=cancel, fault=fault)
        if outcome is not None:
            self.timer.cancel()
        state = self.tree.phase, self.arm.stage, outcome
        if state != self.last_state or rx-self.last_report >= 10**9:
            self.status.publish(String(data=json.dumps(dict(self.tree.summary(), sim_ns=now),
                                                       allow_nan=False)))
            self.last_state, self.last_report = state, rx

    def close(self):
        if self.closed:
            return
        self.tick(cancel=True)
        self.closed = True
        self.node.destroy_timer(self.timer)
        self.node.destroy_service(self.cancel)
        self.node.destroy_subscription(self.wheels)
        self.node.destroy_subscription(self.output)
        self.node.destroy_publisher(self.status)
