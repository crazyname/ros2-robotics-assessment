"""Jazzy graph smoke test (B3.1 empty & B3.2 loaded carry-release).

Run only against a dedicated simulator ROS domain (e.g. ROS_DOMAIN_ID=88).
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rosgraph_msgs.msg import Clock as ClockMsg
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool, Trigger

from .sim import JOINTS

TARGET_XY = (0.65, 0.27)
TARGET_RADIUS = 0.15


def yaw_diff(a, b):
    return math.atan2(math.sin(b - a), math.cos(b - a))


def summarize_samples(samples):
    if not samples:
        return {}
    rp = np.array([s["rpy"][:2] for s in samples], dtype=float)
    q_err = np.array([np.asarray(s["joints"]) - np.asarray(s["target"]) for s in samples], dtype=float)
    zs = [s["position"][2] for s in samples]
    return {
        "samples": len(samples),
        "roll_rms_rad": float(np.sqrt(np.mean(rp[:, 0] ** 2))),
        "pitch_rms_rad": float(np.sqrt(np.mean(rp[:, 1] ** 2))),
        "max_abs_roll_pitch_rad": float(np.max(np.abs(rp))),
        "joint_tracking_rms_rad": float(np.sqrt(np.mean(q_err ** 2))),
        "height_mean_m": float(np.mean(zs)),
    }


def main(args=None):
    parser = argparse.ArgumentParser(description="Go2 B3 ROS 2 Jazzy graph smoke test")
    parser.add_argument("--mode", choices=("auto", "empty", "loaded"), default="auto")
    parser.add_argument("--save-json", type=Path, default=None)
    parser.add_argument("--save-csv", type=Path, default=None)
    parser.add_argument("--g4", action="store_true", help="also exercise G4 via ROS topics and services")
    cli_args, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)
    node = Node("go2_b3_ros_smoke")
    state = {}
    observed = {}
    stage_samples = []
    csv_rows = []
    current_phase = ["init"]

    pub = node.create_publisher(Twist, "/cmd_vel", 10)

    def on_status(m):
        data = json.loads(m.data)
        state.clear()
        state.update(data)
        stage_samples.append(data)
        if cli_args.save_csv is not None:
            j = observed.get("joint")
            im = observed.get("imu")
            row = {
                "sim_t_s": round(float(data["t"]), 6),
                "clock_topic_s": round(float(observed.get("clock", data["t"])), 6),
                "phase": current_phase[0],
                "enabled": data["enabled"],
                "attached": data["attached"],
                "watchdog": data["watchdog"],
                "foot_contacts": sum(data["foot_contacts"]),
                "x": round(data["position"][0], 6),
                "y": round(data["position"][1], 6),
                "z": round(data["position"][2], 6),
                "roll": round(data["rpy"][0], 6),
                "pitch": round(data["rpy"][1], 6),
                "yaw": round(data["rpy"][2], 6),
                "vx_cmd": round(data["cmd"][0], 6),
                "wz_cmd": round(data["cmd"][1], 6),
                "vx_filtered": round(data["filtered"][0], 6),
                "wz_filtered": round(data["filtered"][1], 6),
                "payload_x": round(data["payload"][0], 6),
                "payload_y": round(data["payload"][1], 6),
                "payload_z": round(data["payload"][2], 6),
                "payload_distance": round(data["payload_distance"], 6),
                "imu_gz": round(float(im.angular_velocity.z), 6) if im else 0.0,
            }
            for idx_j, jname in enumerate(JOINTS):
                row[f"q_{jname}"] = round(float(j.position[idx_j]), 6) if j else round(data["joints"][idx_j], 6)
                row[f"tau_{jname}"] = round(float(j.effort[idx_j]), 6) if j else round(data["efforts"][idx_j], 6)
            csv_rows.append(row)

    def on_joint(m):
        observed["joint"] = m

    def on_imu(m):
        observed["imu"] = m

    def on_odom(m):
        observed["odom"] = m

    def on_attached(m):
        observed["attached"] = bool(m.data)

    def on_clock(m):
        observed["clock"] = m.clock.sec + m.clock.nanosec * 1e-9

    subs = [
        node.create_subscription(String, "/go2/status", on_status, 10),
        node.create_subscription(JointState, "/joint_states", on_joint, 10),
        node.create_subscription(Imu, "/imu/data", on_imu, 10),
        node.create_subscription(Odometry, "/go2/odom", on_odom, 10),
        node.create_subscription(Bool, "/go2/attached", on_attached, 10),
        node.create_subscription(ClockMsg, "/clock", on_clock, 10),
    ]
    reset_client = node.create_client(Trigger, "/go2/reset")
    stand_client = node.create_client(SetBool, "/go2/stand")
    release_client = node.create_client(Trigger, "/go2/release")

    try:
        def call_service(client, req, expect_success=True):
            if not client.wait_for_service(timeout_sec=10):
                raise RuntimeError(f"required ROS service unavailable: {client.srv_name}")
            fut = client.call_async(req)
            rclpy.spin_until_future_complete(node, fut, timeout_sec=5)
            if not fut.done() or fut.result() is None:
                raise RuntimeError(f"service timed out: {client.srv_name}")
            res = fut.result()
            if expect_success and not res.success:
                raise RuntimeError(f"service failed ({client.srv_name}): {res.message}")
            return res

        def wait_state(timeout=5.0):
            deadline = time.monotonic() + timeout
            while not state and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)
            if not state:
                raise RuntimeError("no /go2/status received")
            return dict(state)

        def stage(sim_duration, v=None, w=None, phase_name=None, twist=None):
            if phase_name:
                current_phase[0] = phase_name
            for _ in range(15):
                rclpy.spin_once(node, timeout_sec=0.0)
            s0 = wait_state()
            t0 = s0["t"]
            stage_samples.clear()
            wall_deadline = time.monotonic() + max(sim_duration * 3.0 + 5.0, 10.0)
            while (state.get("t", t0) - t0) < sim_duration:
                if time.monotonic() > wall_deadline:
                    raise RuntimeError(f"simulation time stalled during stage ({sim_duration}s)")
                if twist is not None:
                    pub.publish(twist)
                elif v is not None:
                    msg = Twist()
                    msg.linear.x = float(v)
                    msg.angular.z = float(w)
                    pub.publish(msg)
                rclpy.spin_once(node, timeout_sec=0.02)
                time.sleep(0.015)
            if state.get("fault"):
                raise RuntimeError(state["fault"])
            return dict(state), list(stage_samples)

        def wait_reset(timeout=5.0):
            state.clear()
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)
                if state and state.get("t", 999.0) < 0.5 and not state.get("enabled", True):
                    return dict(state)
            raise RuntimeError("did not receive post-reset /go2/status")

        call_service(reset_client, Trigger.Request(), expect_success=True)
        wait_reset()
        after_reset, _ = stage(0.5)
        detected_loaded = bool(after_reset["attached"])
        if cli_args.mode == "empty" and detected_loaded:
            raise RuntimeError("expected empty mode (loaded:=false), but simulator is loaded")
        if cli_args.mode == "loaded" and not detected_loaded:
            raise RuntimeError("expected loaded mode (loaded:=true), but simulator is empty")
        loaded = detected_loaded

        # Release must be refused while disarmed (both empty and loaded)
        refused_disarmed = call_service(release_client, Trigger.Request(), expect_success=False)
        assert not refused_disarmed.success

        req = SetBool.Request()
        req.data = True
        call_service(stand_client, req, expect_success=True)
        start, _ = stage(2.0)

        for key in ("joint", "imu", "odom", "attached", "clock"):
            if key not in observed:
                raise RuntimeError(f"missing ROS topic feedback: {key}")
        j = observed["joint"]
        assert j.name == list(JOINTS) and len(j.position) == 12 and len(j.velocity) == 12 and len(j.effort) == 12
        im = observed["imu"]
        quat = [im.orientation.w, im.orientation.x, im.orientation.y, im.orientation.z]
        assert abs(sum(x * x for x in quat) - 1.0) < 0.01
        assert sum(start["foot_contacts"]) == 4
        assert observed["attached"] == loaded

        fwd, fwd_samples = stage(5.0, 0.13, 0.0)
        fwd_dx = fwd["position"][0] - start["position"][0]
        fwd_dy = fwd["position"][1] - start["position"][1]
        assert fwd_dx > 0.35 and abs(fwd_dy) < 0.15, f"unexpected forward delta: dx={fwd_dx}, dy={fwd_dy}"
        fwd_metrics = summarize_samples(fwd_samples)

        stopped, _ = stage(2.0)
        assert stopped["watchdog"] and max(abs(x) for x in stopped["filtered"]) < 0.005
        stop_speed = math.hypot(*stopped["velocity"][:2])
        assert stop_speed < 0.05

        release_report = None
        if loaded:
            hold, hold_samples = stage(1.0)
            all_carry = fwd_samples + hold_samples
            max_clamp_err = max(s["payload_distance"] for s in all_carry)
            assert all(s["attached"] for s in all_carry), "payload detached before release"
            assert max_clamp_err < 0.01, f"clamp drift too large: {max_clamp_err}"
            pre_xy = hold["payload"][:2]
            pre_err = math.hypot(pre_xy[0] - TARGET_XY[0], pre_xy[1] - TARGET_XY[1])
            assert pre_err <= TARGET_RADIUS, f"payload not over target before release: err={pre_err}"
            rel_res = call_service(release_client, Trigger.Request(), expect_success=True)
            released, rel_samples = stage(2.0)
            assert not released["attached"] and observed["attached"] is False
            px, py, pz = released["payload"]
            land_err = math.hypot(px - TARGET_XY[0], py - TARGET_XY[1])
            assert abs(pz - 0.035) < 0.005, f"payload not settled on ground: z={pz}"
            assert land_err <= TARGET_RADIUS, f"payload outside target zone: err={land_err}"
            release_report = {
                "refused_when_disarmed": not refused_disarmed.success,
                "release_message": rel_res.message,
                "max_clamped_payload_error_m": float(max_clamp_err),
                "pre_release_target_error_m": float(pre_err),
                "payload_rest_xyz": [float(px), float(py), float(pz)],
                "target_center_xy": list(TARGET_XY),
                "target_radius_m": TARGET_RADIUS,
                "landing_error_xy_m": float(land_err),
                "attached_after_release": bool(released["attached"]),
            }

        left, _ = stage(4.0, 0.0, 0.35)
        left_rad = yaw_diff(stopped["rpy"][2], left["rpy"][2])
        assert left_rad > 0.5, f"left turn too small: {left_rad}"
        stable, _ = stage(2.0, 0.0, 0.0)
        right, _ = stage(4.0, 0.0, -0.35)
        right_rad = yaw_diff(stable["rpy"][2], right["rpy"][2])
        assert right_rad < -0.5, f"right turn too small: {right_rad}"
        stage(2.0, 0.0, 0.0)

        call_service(reset_client, Trigger.Request(), expect_success=True)
        wait_reset()
        reset_s, _ = stage(0.5)
        assert not reset_s["enabled"] and reset_s["watchdog"] and reset_s["attached"] == loaded

        g4 = None
        if cli_args.g4:
            refused = call_service(release_client, Trigger.Request(), expect_success=False)
            fresh, _ = stage(.1, phase_name="g4_disarmed_release")
            assert not refused.success and fresh["attached"] == loaded
            call_service(stand_client, req)
            stood, _ = stage(2., phase_name="g4_stand")
            assert stood["enabled"] and all(stood["foot_contacts"])
            moving, _ = stage(1., .13, 0., "g4_move")
            assert moving["filtered"][0] > .01 and not moving["watchdog"]
            refused = call_service(release_client, Trigger.Request(), expect_success=False)
            fresh, _ = stage(.1, .13, 0., "g4_moving_release")
            assert not refused.success and fresh["attached"] == loaded and fresh["filtered"][0] > .01

            for name in ("non_planar", "non_finite"):
                invalid = Twist()
                invalid.linear.x = .13
                if name == "non_planar":
                    invalid.linear.y = .1
                else:
                    invalid.angular.z = float("nan")
                invalidated, _ = stage(.30, phase_name=f"g4_{name}", twist=invalid)
                assert invalidated["cmd"] == [0., 0.] and invalidated["watchdog"], (name, invalidated["cmd"], invalidated["watchdog"])
                recovered, _ = stage(1., .13, 0., "g4_resume")
                assert recovered["filtered"][0] > .01 and not recovered["watchdog"]

            stopped_g4, _ = stage(2., phase_name="g4_drop_command")
            end_speed = math.hypot(*stopped_g4["velocity"])
            assert stopped_g4["watchdog"] and max(map(abs, stopped_g4["filtered"])) < .005
            assert end_speed < .04 and all(stopped_g4["foot_contacts"])
            active, _ = stage(1., .13, 0., "g4_pre_reset")
            assert not active["watchdog"] and active["filtered"][0] > .01
            call_service(reset_client, Trigger.Request())
            fresh = wait_reset()
            assert not fresh["fault"] and fresh["attached"] == loaded and fresh["watchdog"]
            assert fresh["cmd"] == fresh["filtered"] == [0., 0.]
            call_service(stand_client, req)
            stood, _ = stage(2., phase_name="g4_restand")
            assert stood["enabled"] and all(stood["foot_contacts"]) and stood["watchdog"]
            assert stood["cmd"] == stood["filtered"] == [0., 0.]
            walked, _ = stage(5., .13, 0., "g4_walk_after_reset")
            dx = walked["position"][0] - stood["position"][0]
            dy = walked["position"][1] - stood["position"][1]
            assert dx > .35 and abs(dy) < .15
            stage(2., phase_name="g4_final_stop")
            call_service(reset_client, Trigger.Request())
            wait_reset()
            g4 = {"release_refused_when_disarmed_and_moving": True, "expected_attachment": loaded,
                  "invalid_twists_rejected": ["non_planar", "non_finite"],
                  "watchdog_end_speed_mps": end_speed, "forward_after_reset_m": dx, "pass": True}

        result = {
            "scope": "ROS 2 Jazzy live graph smoke",
            "mode": "loaded" if loaded else "empty",
            "sim_time_before_reset_s": float(right["t"]),
            "forward_m": float(fwd_dx),
            "lateral_m": float(fwd_dy),
            "forward_metrics": fwd_metrics,
            "left_rad": float(left_rad),
            "right_rad": float(right_rad),
            "stop_speed_mps": float(stop_speed),
            "joint_feedback": len(j.position),
            "topics_verified": ["/clock", "/cmd_vel", "/joint_states", "/imu/data", "/go2/odom", "/go2/attached", "/go2/status"],
            "services_verified": ["/go2/reset", "/go2/stand", "/go2/release"],
            "release": release_report,
            "pass": True,
        }
        if g4 is not None:
            result["g4"] = g4
        if cli_args.save_csv is not None and csv_rows:
            cli_args.save_csv.parent.mkdir(parents=True, exist_ok=True)
            with cli_args.save_csv.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
                writer.writeheader()
                writer.writerows(csv_rows)
        if cli_args.save_json is not None:
            cli_args.save_json.parent.mkdir(parents=True, exist_ok=True)
            cli_args.save_json.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
    except (AssertionError, RuntimeError) as error:
        if cli_args.save_json is not None:
            failure = {"scope": "ROS 2 Jazzy live graph smoke", "mode": cli_args.mode,
                       "phase": current_phase[0], "error_type": type(error).__name__,
                       "error": str(error), "pass": False}
            cli_args.save_json.parent.mkdir(parents=True, exist_ok=True)
            cli_args.save_json.write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        pub.publish(Twist())
        _ = subs
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
