#!/usr/bin/env python3
"""Passive stock M1 TF worker. No Gazebo clients, actions or command publishers."""
from argparse import ArgumentParser
from collections import deque
from hashlib import sha256
from hmac import digest
import json
from math import cos, isfinite, pi, sin
import os
import re
import sys
from time import monotonic_ns

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

from m1_passive_odom import MAX_AGE_NS, WHEEL_ORDER, PassiveOdom, Stamp, WheelFrame

NAME = "m1_passive_odom"
HEALTH = "/m1/passive_odom/health"
JOINT, CLOCK, TF, STATIC = "/joint_states", "/clock", "/tf", "/tf_static"
INPUTS = {JOINT: ("joint_state_broadcaster", "sensor_msgs/msg/JointState"),
          CLOCK: ("ros_gz_bridge", "rosgraph_msgs/msg/Clock")}
TF_TYPE = "tf2_msgs/msg/TFMessage"
UNKNOWN = ("_NODE_NAME_UNKNOWN_", "_NODE_NAMESPACE_UNKNOWN_")
JOIN_NS, GRAPH_NS, STARTUP_NS = 20_000_000, 15_000_000, 10_000_000_000
ARM = tuple(f"arm_{i}_joint" for i in range(1, 5))


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def ns(stamp):
    need(0 <= stamp.nanosec < 1_000_000_000, "bad_ros_time")
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def body_json(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sig(t):
    p, q = t.transform.translation, t.transform.rotation
    return (ns(t.header.stamp), t.header.frame_id, t.child_frame_id,
            p.x, p.y, p.z, q.x, q.y, q.z, q.w)


class PassiveNode(Node):
    def __init__(self, run_id, authored_spawn, key):
        super().__init__(NAME, namespace="/", use_global_arguments=False, enable_rosout=False,
                         start_parameter_services=False,
                         parameter_overrides=[Parameter("start_type_description_service", value=False)])
        self.run_id, self.spawn, self.key = run_id, authored_spawn, key
        self.begin, self.graph_at, self.seq = monotonic_ns(), 0, 0
        self.clock = self.last_joint = self.core = self.original_parked = None
        self.pending, self.own = deque(), deque(maxlen=128)
        self.gids, self.tf_gids = {}, {}
        self.waiting_tf = self.boot_duplicate = False
        self.tf_unknown_since = 0
        self.parked_count = 0
        self.tf = self.create_publisher(TFMessage, TF, 64)
        self.health = self.create_publisher(String, HEALTH, 1)
        self.create_subscription(Clock, CLOCK, self.clock_event, qos_profile_sensor_data)
        self.create_subscription(JointState, JOINT, self.joint_event, qos_profile_sensor_data)
        self.create_subscription(TFMessage, TF, lambda msg: self.edge(msg, False), 64)
        self.create_subscription(TFMessage, STATIC, lambda msg: self.edge(msg, True),
                                 QoSProfile(depth=64, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    @staticmethod
    def endpoint(row, name, typ):
        gid = bytes(row.endpoint_gid)
        need((row.node_name, row.node_namespace, row.topic_type) == (name, "/", typ)
             and len(gid) in (16, 24) and any(gid), "wrong_endpoint:" + name)
        return gid

    def refresh_graph(self, now):
        if self.graph_at and now - self.graph_at < GRAPH_NS:
            return
        found = {}
        for topic, (name, typ) in INPUTS.items():
            rows = self.get_publishers_info_by_topic(topic)
            need(len(rows) <= 1, "competing_input:" + topic)
            if rows and (rows[0].node_name, rows[0].node_namespace) != UNKNOWN:
                found[topic] = self.endpoint(rows[0], name, typ)
            if self.gids:
                need(found.get(topic) == self.gids[topic], "input_lost_or_changed:" + topic)
        # Jazzy creates this endpoint even when enable_odom_tf is false.
        # M1 separately reads that parameter; edge() still forbids extra data.
        allowed = {NAME, "robot_state_publisher", "amcl", "base_controller"}
        live_tf, unknown = {}, 0
        for row in self.get_publishers_info_by_topic(TF):
            owner = row.node_name
            if (owner, row.node_namespace) == UNKNOWN:
                unknown += 1
                need(row.topic_type == TF_TYPE, "unknown_tf_type")
                continue
            need(owner in allowed and owner not in live_tf, "competing_tf:" + owner)
            live_tf[owner] = self.endpoint(row, owner, TF_TYPE)
        if self.gids:
            need(all(live_tf.get(owner) == gid for owner, gid in self.tf_gids.items()),
                 "tf_source_lost_or_changed")
        ready = len(found) == len(INPUTS) and {NAME, "base_controller"} <= live_tf.keys()
        checked = monotonic_ns()
        need(checked - now < JOIN_NS, "graph_check_overrun")
        if unknown:
            if self.gids:
                # Nav2's configure can briefly expose an unattributed TF endpoint.
                # Suspend publication during that one discovery join; never rebind.
                need(unknown == 1 and "amcl" not in live_tf and "amcl" not in self.tf_gids,
                     "unattributed_tf_after_bind")
                self.tf_unknown_since = self.tf_unknown_since or checked
                need(checked - self.tf_unknown_since < JOIN_NS, "unattributed_tf_timeout")
            self.waiting_tf = True
        else:
            if self.tf_unknown_since:
                need("amcl" in live_tf and checked - self.tf_unknown_since < JOIN_NS,
                     "unexpected_tf_discovery")
            self.tf_unknown_since, self.waiting_tf = 0, False
            if ready and not self.gids:
                self.gids = found
            if self.gids:
                self.tf_gids.update(live_tf)
        self.graph_at = checked

    def edge(self, msg, static):
        for t in msg.transforms:
            parent, child = t.header.frame_id, t.child_frame_id
            # Exact root edge only; any alternate parent, inverse or a slash
            # alias faults. Prevent a static map/odom edge too.
            if child.lstrip("/") == "odom":
                need(not static and child == "odom" and parent == "map", "foreign_map_odom_edge")
            elif child.lstrip("/") == "base_footprint":
                echo = _sig(t)
                need(not static and parent == "odom" and child == "base_footprint"
                     and echo in self.own, "foreign_or_repeated_base_odom_edge")
                self.own.remove(echo)

    def clock_event(self, msg):
        if not self.gids:
            return
        stamp = ns(msg.clock)
        if self.clock and stamp == self.clock.sim_ns:
            return  # Preserves first monotonic receipt; a paused clock expires.
        if not self.clock and stamp == 0:
            return
        need(stamp > 0 and (not self.clock or stamp > self.clock.sim_ns), "clock_reversed")
        self.clock = Stamp(stamp, monotonic_ns())

    def joint_event(self, msg):
        if not self.gids:
            return
        now, stamp = monotonic_ns(), ns(msg.header.stamp)
        need(type(msg.header.frame_id) is str and len(msg.header.frame_id) < 129
             and len(msg.name) == len(msg.position) == len(msg.velocity) == 8
             and set(msg.name) == set(WHEEL_ORDER + ARM)
             and all(map(isfinite, (*msg.position, *msg.velocity))), "bad_stock_joint_frame")
        frame = WheelFrame(Stamp(stamp, now), tuple(msg.name), tuple(msg.position), tuple(msg.velocity))
        if not self.last_joint and stamp == 0:
            return
        if self.last_joint:
            old, old_frame = self.last_joint
            if (not self.core and not self.boot_duplicate and self.clock is not None
                    and 0 < stamp == old.stamp.sim_ns == self.clock.sim_ns
                    and now - self.clock.first_rx_ns < MAX_AGE_NS
                    and 0 < now - old.stamp.first_rx_ns < JOIN_NS
                    and frame.names == old.names and old_frame == msg.header.frame_id
                    and max(map(abs, old.velocities + frame.velocities)) <= 1e-6
                    and all(abs(a-b) <= 1e-12 for a, b in
                            zip(old.positions + old.velocities, frame.positions + frame.velocities))):
                self.boot_duplicate = True
                return
            need(stamp > old.stamp.sim_ns and now > old.stamp.first_rx_ns, "joint_repeated_or_reversed")
        need(stamp > 0 and len(self.pending) < 4, "joint_join_overflow_or_no_stamp")
        self.last_joint = frame, msg.header.frame_id
        self.pending.append(frame)

    def emit(self, state, *, frame=None, estimate=None, reason=""):
        now = monotonic_ns()
        if state == "ready":
            need(now-self.graph_at < JOIN_NS and self.clock and
                 0 <= now-self.clock.first_rx_ns < 250_000_000 and
                 0 <= now-frame.stamp.first_rx_ns < 250_000_000, "expired_before_health")
        self.seq += 1
        row = dict(schema="m1-passive-odom/v1", run_id=self.run_id, state=state, sequence=self.seq,
                   stamp_ns=frame.stamp.sim_ns if frame else 0,
                   joint_rx_ns=frame.stamp.first_rx_ns if frame else 0,
                   clock_ns=self.clock.sim_ns if self.clock else 0,
                   clock_rx_ns=self.clock.first_rx_ns if self.clock else 0,
                   issued_ns=now, graph_checked_ns=self.graph_at, authored_spawn=self.spawn,
                   odom_frame="odom", base_frame="base_footprint", reason=reason,
                   joint_gid=self.gids.get(JOINT, b"").hex(), clock_gid=self.gids.get(CLOCK, b"").hex(),
                   wheel_positions=[frame.positions[frame.names.index(n)] for n in WHEEL_ORDER] if frame else [],
                   odom_xyyaw=[estimate.base_x, estimate.base_y, estimate.base_yaw] if estimate else [])
        body = body_json(row)
        self.health.publish(String(data=body_json({"body": body, "mac": digest(self.key, body.encode(), sha256).hex()})))

    def tick(self):
        now = monotonic_ns()
        self.refresh_graph(now)
        now = monotonic_ns()
        if self.seq == 0:
            need(now-self.begin < STARTUP_NS, "passive_odom_startup_timeout")
        if not self.gids:
            return
        gids = dict(joint_gid=self.gids[JOINT], clock_gid=self.gids[CLOCK])
        if self.core:
            self.core.check(self.clock, now, **gids)
        if self.waiting_tf:
            return
        while self.pending:
            frame = self.pending[0]
            now = monotonic_ns()
            if not self.clock or frame.stamp.sim_ns > self.clock.sim_ns:
                need(now-frame.stamp.first_rx_ns < JOIN_NS, "wheel_clock_join_timeout")
                return
            self.pending.popleft()
            need(0 <= now-self.clock.first_rx_ns < MAX_AGE_NS and
                 0 <= self.clock.sim_ns-frame.stamp.sim_ns < MAX_AGE_NS and
                 0 <= now-frame.stamp.first_rx_ns < MAX_AGE_NS, "stale_parked_or_wheel_frame")
            if not self.core:
                # M1 also owns the independent zero-output/parked authority;
                # this local quiet envelope can't approve a restart/reset.
                i = [frame.names.index(n) for n in WHEEL_ORDER]
                q = [frame.positions[j] for j in i]
                if self.original_parked is None:
                    self.original_parked = frame.stamp, q
                stamp, q0 = self.original_parked
                need(max(abs(frame.velocities[j]) for j in i) <= .12 and
                     all(abs(a-b) <= .004 for a, b in zip(q, q0)), "nonstationary_authored_origin")
                self.parked_count += 1
                if (self.parked_count < 3 or frame.stamp.sim_ns-stamp.sim_ns < MAX_AGE_NS
                        or frame.stamp.first_rx_ns-stamp.first_rx_ns < MAX_AGE_NS):
                    continue
                self.core = PassiveOdom(self.spawn, **gids)
                parked = True
            else:
                parked = False
            estimate = self.core.ingest(frame, self.clock, now, parked=parked, **gids)
            t = TransformStamped()
            t.header.stamp.sec, t.header.stamp.nanosec = divmod(frame.stamp.sim_ns, 1_000_000_000)
            t.header.frame_id, t.child_frame_id = "odom", "base_footprint"
            t.transform.translation.x, t.transform.translation.y = estimate.base_x, estimate.base_y
            t.transform.rotation.z = sin(estimate.base_yaw / 2.)
            t.transform.rotation.w = cos(estimate.base_yaw / 2.)
            send_now = monotonic_ns()
            need(0 <= send_now - self.graph_at < JOIN_NS, "expired_before_tf")
            self.core.check(self.clock, send_now, **gids)
            self.own.append(_sig(t))
            self.tf.publish(TFMessage(transforms=[t]))
            self.emit("ready", frame=frame, estimate=estimate)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-id", required=True)
    cli.add_argument("--spawn", nargs=3, required=True, type=float, metavar=("X", "Y", "YAW"))
    options = cli.parse_args()
    key = os.environ.pop("M1_PASSIVE_ODOM_KEY", "")
    need(re.fullmatch(r"[0-9a-f]{64}", key) and re.fullmatch(r"[0-9a-f]{32}", options.run_id)
         and all(map(isfinite, options.spawn)) and abs(options.spawn[2]) <= pi,
         "bad_passive_odom_scope")
    need(os.getenv("ROS_AUTOMATIC_DISCOVERY_RANGE") == "LOCALHOST"
         and os.getenv("GZ_IP") == "127.0.0.1" and os.getenv("GZ_PARTITION")
         and 1 <= int(os.getenv("ROS_DOMAIN_ID", "0")) <= 232, "require_isolated_simulation")
    rclpy.init(args=[])
    node = PassiveNode(options.run_id, tuple(options.spawn), bytes.fromhex(key))
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        while rclpy.ok():
            executor.spin_once(timeout_sec=.005)
            node.tick()
        return 0
    except Exception as error:
        if rclpy.ok():
            node.emit("fault", reason=str(error))
            print("passive odom stopped:", error, file=sys.stderr, flush=True)
            return 1
        return 0  # External supervisor shutdown; no stale heartbeat survives.
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
