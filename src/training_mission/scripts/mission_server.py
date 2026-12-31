#!/usr/bin/env python3
"""Unified ROS 2 Action server for single- and multi-item cargo delivery (M4).

Exposes:
  - Action:  /training/deliver_cargo (training_mission/action/DeliverCargo)
  - Topic:   /training/mission/status (std_msgs/msg/String, transient_local JSON)
  - Service: /training/mission/cancel (std_srvs/srv/Trigger)

Supports cancellation, per-item timeout, safe zero-velocity stop, and ordered
multi-item queues with independent offline audit verification.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger

from training_mission.action import DeliverCargo

VALID_CATEGORIES = ('food', 'tool', 'instrument', 'medicine')


class MissionActionServer(Node):
    """Serialized mission queue supervisor backed by isolated Gazebo runs."""

    def __init__(self):
        super().__init__('training_mission_server')
        self.workspace = Path(
            self.declare_parameter('workspace_dir', os.getcwd()).value
        ).resolve()
        self.build_dir = self.declare_parameter('build_dir', '').value
        self.item_timeout_s = float(
            self.declare_parameter('item_timeout_s', 1400.0).value
        )
        self.max_retries = int(
            self.declare_parameter('max_retries', 2).value
        )
        self.continuous = bool(
            self.declare_parameter('continuous', True).value
        )
        self.dry_run = bool(self.declare_parameter('dry_run', False).value)

        self._lock = threading.Lock()
        self._active_goal = None
        self._active_proc = None
        self._cancel_requested = False

        self._status_pub = self.create_publisher(
            String,
            '/training/mission/status',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self._cb_group = ReentrantCallbackGroup()
        self._cancel_srv = self.create_service(
            Trigger,
            '/training/mission/cancel',
            self._handle_cancel_service,
            callback_group=self._cb_group,
        )
        self._action_server = ActionServer(
            self,
            DeliverCargo,
            '/training/deliver_cargo',
            execute_callback=self._execute_goal,
            goal_callback=self._goal_callback,
            cancel_callback=self._cancel_callback,
            callback_group=self._cb_group,
        )
        self._publish_status('IDLE', '', 0, 0, 'ready')
        self.get_logger().info(
            f'MissionActionServer ready (workspace={self.workspace}, '
            f'build_dir={self.build_dir or "<auto>"}, dry_run={self.dry_run})'
        )

    def _publish_status(self, phase, category, index, total, detail=''):
        payload = dict(
            phase=phase,
            current_category=category,
            item_index=index,
            total_items=total,
            detail=detail,
            stamp_s=time.time(),
        )
        self._status_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def _goal_callback(self, goal_request):
        cats = list(goal_request.categories)
        if not cats or any(c not in VALID_CATEGORIES for c in cats):
            self.get_logger().warning(f'Rejected invalid goal categories: {cats}')
            return GoalResponse.REJECT
        if len(set(cats)) != len(cats):
            self.get_logger().warning(f'Rejected duplicate categories in queue: {cats}')
            return GoalResponse.REJECT
        with self._lock:
            if self._active_goal is not None:
                self.get_logger().warning('Rejected goal: another mission is active')
                return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _cancel_callback(self, goal_handle):
        self.get_logger().info('Cancel requested via Action API')
        self._request_abort()
        return CancelResponse.ACCEPT

    def _handle_cancel_service(self, _req, resp):
        self.get_logger().info('Emergency cancel requested via /training/mission/cancel')
        aborted = self._request_abort()
        resp.success = True
        resp.message = 'cancel_signalled' if aborted else 'no_active_mission'
        return resp

    def _request_abort(self):
        with self._lock:
            self._cancel_requested = True
            proc = self._active_proc
            active = self._active_goal is not None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        return active

    def _run_single_item(self, category, goal_handle, idx, total, t0):
        def feedback(phase):
            fb = DeliverCargo.Feedback()
            fb.current_category = category
            fb.item_index = idx
            fb.total_items = total
            fb.phase = phase
            fb.elapsed_s = time.monotonic() - t0
            goal_handle.publish_feedback(fb)
            self._publish_status(phase, category, idx, total)

        if self.dry_run:
            for phase in ('SEARCHING', 'APPROACHING', 'PICKING', 'CARRYING', 'PLACING', 'VERIFYING'):
                if goal_handle.is_cancel_requested or self._cancel_requested:
                    return 'CANCELLED', 'cancel_requested'
                feedback(phase)
                time.sleep(0.05)
            return 'SUCCEEDED', 'dry_run_ok'

        if not self.build_dir or not Path(self.build_dir, 'install/local_setup.bash').is_file():
            return 'FAILED', 'missing_build_dir'

        feedback('SEARCHING')
        env = os.environ.copy()
        env['M1_TARGET_CLASS'] = category
        cmd = ['bash', str(self.workspace / 'tools/run_m1_local.sh'), 'deliver', self.build_dir]
        trial_dir = None
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.workspace),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        with self._lock:
            self._active_proc = proc

        deadline = time.monotonic() + self.item_timeout_s
        try:
            while proc.poll() is None:
                if goal_handle.is_cancel_requested or self._cancel_requested:
                    try:
                        os.killpg(proc.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=15.0)
                    return 'CANCELLED', 'cancel_requested'
                if time.monotonic() > deadline:
                    try:
                        os.killpg(proc.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=15.0)
                    return 'TIMED_OUT', 'item_timeout'
                line = proc.stdout.readline()
                if line:
                    text = line.strip()
                    if text.startswith('Evidence:'):
                        trial_dir = text.split(':', 1)[1].strip()
                        feedback('APPROACHING')
                else:
                    time.sleep(0.1)
            for line in proc.stdout:
                if line.startswith('Evidence:'):
                    trial_dir = line.split(':', 1)[1].strip()
            rc = proc.returncode
        finally:
            with self._lock:
                self._active_proc = None

        if goal_handle.is_cancel_requested or self._cancel_requested:
            return 'CANCELLED', 'cancel_requested'
        if rc != 0 or not trial_dir:
            return 'FAILED', f'sim_exit_{rc}'

        feedback('VERIFYING')
        audit = subprocess.run(
            ['python3', str(self.workspace / 'tools/audit_m1_local.py'), trial_dir],
            cwd=str(self.workspace),
            capture_output=True,
            text=True,
            timeout=60.0,
        )
        if audit.returncode != 0:
            return 'FAILED', f'audit_exit_{audit.returncode}'
        report = json.loads(audit.stdout)
        delivery = report.get('delivery', {})
        if delivery.get('verified') is True:
            return 'SUCCEEDED', trial_dir
        return 'FAILED', 'audit_failed:' + ','.join(delivery.get('failed', ['unknown']))

    def _run_continuous_queue(self, cats, goal_handle, t0):
        def feedback(phase, idx=0):
            fb = DeliverCargo.Feedback()
            fb.current_category = cats[min(idx, len(cats) - 1)]
            fb.item_index = idx
            fb.total_items = len(cats)
            fb.phase = phase
            fb.elapsed_s = time.monotonic() - t0
            goal_handle.publish_feedback(fb)
            self._publish_status(phase, fb.current_category, idx, len(cats))

        if not self.build_dir or not Path(self.build_dir, 'install/local_setup.bash').is_file():
            return 'FAILED', 'missing_build_dir'

        feedback('SEARCHING', 0)
        env = os.environ.copy()
        env['M1_TARGET_CLASSES'] = ','.join(cats)
        env['M1_TARGET_CLASS'] = cats[0]
        cmd = ['bash', str(self.workspace / 'tools/run_m1_local.sh'), 'deliver_all', self.build_dir]
        trial_dir = None
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.workspace),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        with self._lock:
            self._active_proc = proc

        deadline = time.monotonic() + self.item_timeout_s * len(cats)
        try:
            while proc.poll() is None:
                if goal_handle.is_cancel_requested or self._cancel_requested:
                    try:
                        os.killpg(proc.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=15.0)
                    return 'CANCELLED', 'cancel_requested'
                if time.monotonic() > deadline:
                    try:
                        os.killpg(proc.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=15.0)
                    return 'TIMED_OUT', 'continuous_mission_timeout'
                line = proc.stdout.readline()
                if line:
                    text = line.strip()
                    if text.startswith('Evidence:'):
                        trial_dir = text.split(':', 1)[1].strip()
                        feedback('CARRYING', 0)
                else:
                    time.sleep(0.1)
            for line in proc.stdout:
                if line.startswith('Evidence:'):
                    trial_dir = line.split(':', 1)[1].strip()
            rc = proc.returncode
        finally:
            with self._lock:
                self._active_proc = None

        if goal_handle.is_cancel_requested or self._cancel_requested:
            return 'CANCELLED', 'cancel_requested'
        if rc != 0 or not trial_dir:
            return 'FAILED', f'sim_exit_{rc}'

        feedback('VERIFYING', len(cats) - 1)
        audit = subprocess.run(
            ['python3', str(self.workspace / 'tools/audit_m1_local.py'), trial_dir],
            cwd=str(self.workspace),
            capture_output=True,
            text=True,
            timeout=120.0,
        )
        if audit.returncode != 0:
            return 'FAILED', f'audit_exit_{audit.returncode}'
        report = json.loads(audit.stdout)
        da = report.get('delivery_all', {})
        if da.get('verified') is True:
            return 'SUCCEEDED', trial_dir
        return 'FAILED', 'audit_failed:' + ','.join(da.get('failed', ['unknown']))

    def _execute_goal(self, goal_handle):
        cats = list(goal_handle.request.categories)
        allow_partial = bool(goal_handle.request.allow_partial_success)
        t0 = time.monotonic()
        delivered, failed = [], []
        final_state = 'SUCCEEDED'
        message = ''

        with self._lock:
            self._active_goal = goal_handle
            self._cancel_requested = False

        try:
            if self.continuous and not self.dry_run and len(cats) > 1:
                outcome, detail = self._run_continuous_queue(cats, goal_handle, t0)
                if outcome == 'SUCCEEDED':
                    delivered.extend(cats)
                else:
                    failed.extend(cats)
                    final_state = outcome
                    message = detail
            else:
                for idx, category in enumerate(cats):
                    outcome, detail = 'FAILED', 'unattempted'
                    attempts = 1 if self.dry_run else max(1, self.max_retries + 1)
                    for _attempt in range(attempts):
                        outcome, detail = self._run_single_item(category, goal_handle, idx, len(cats), t0)
                        if outcome in ('SUCCEEDED', 'CANCELLED'):
                            break
                    if outcome == 'SUCCEEDED':
                        delivered.append(category)
                    elif outcome == 'CANCELLED':
                        failed.append(category)
                        final_state = 'CANCELLED'
                        message = detail
                        break
                    else:
                        failed.append(category)
                        final_state = outcome
                        message = f'{category}:{detail}'
                        if not allow_partial:
                            break
        finally:
            with self._lock:
                self._active_goal = None
                self._cancel_requested = False

        result = DeliverCargo.Result()
        result.delivered = delivered
        result.failed = failed
        result.elapsed_s = time.monotonic() - t0
        result.final_state = final_state
        result.message = message or f'delivered={len(delivered)}/{len(cats)}'
        result.success = (len(delivered) == len(cats) and not failed)

        if final_state == 'CANCELLED':
            self._publish_status('CANCELLED', '', len(delivered), len(cats), result.message)
            goal_handle.canceled()
        elif result.success or (allow_partial and delivered):
            self._publish_status('SUCCEEDED', '', len(delivered), len(cats), result.message)
            goal_handle.succeed()
        else:
            self._publish_status(final_state, '', len(delivered), len(cats), result.message)
            goal_handle.abort()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = MissionActionServer()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node._request_abort()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
