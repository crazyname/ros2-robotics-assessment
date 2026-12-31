#!/usr/bin/env python3
"""Opt-in M1 run: python3 tools/m1.py tool, from a sourced isolated Jazzy workspace.

Default runs stop at a measured pose and post-stop RGB-D lock. Only the
isolated local pick and deliver profiles may command the arm after verified docking.
"""
from collections import deque
from contextlib import ExitStack
import hashlib
import hmac
import json
from math import atan2, cos, dist, hypot, isfinite, sin, sqrt
import os
import secrets
from pathlib import Path
from queue import Empty, Full, Queue
import signal
import subprocess
import sys
import tempfile
from threading import Thread
from time import monotonic, monotonic_ns
from typing import NamedTuple

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped, TwistStamped
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState, LaserScan
from std_msgs.msg import Bool, String
from training_vision.msg import Target
import xacro
import yaml

from m1_wall_clock_recovery import WallClockStopRecovery
from m1_navigation import (ALIGN_YAW, ApronFrontRoute, CAL_APRON, Grid, HULL, MAX_SPEED, MAX_TURN, RACK_APERTURE_X,
                           RACK_TAIL_RESERVE, RESERVE, TRACK_LIMIT, RackAlongRegression, Route, VIEW,
                           apron_front_clearance, calibration_center, clip, rack_route, rack_viewpoints,
                           require, scan_veto, stowed, swept_clearance, wrap)
from p12_plan import config

ROOT = Path(__file__).resolve().parents[1]
CMD = '/base_controller/cmd_vel'
POSE, VALID = ('/training/localization/' + k for k in ('pose', 'valid'))
SCAN, TARGET = '/training/lidar/scan', '/training/vision/target'
LOCK_RECEIPT = '/m1/depth_evidence/lock_receipt'
PASSIVE_HEALTH, PASSIVE_OWNER = '/m1/passive_odom/health', 'm1_passive_odom'
AMCL_OMNI = 'nav2_amcl::OmniMotionModel'
AUTHORED_SPAWN = (-.4, 0., 0.)
LOCAL_TURN, LOCAL_SPEED, LOCAL_LIMIT = .07, .012, .050
LOCAL_YAW_CHUNK, LOCAL_YAW_BOUTS = .050, 4
LOCAL_FORWARD_CHUNK, LOCAL_FORWARD_BOUTS = .004, 6
LOCAL_LIDAR_MIN = .42
PREDOCK_STANDOFF, PREDOCK_FINAL_LEG, PREDOCK_MAX_PATH = .650, .060, .450
# A conservative design cushion in the authored stock field, not a measured
# absolute AMCL or optical error. It never makes unknown geometry free.
PREDOCK_CUSHION, PREDOCK_TIMEOUT_S = .125, 90.
# Same stock .5s timeout and 10mm coast allowances used in RESERVE.
PREDOCK_BRAKE_RESERVE = MAX_SPEED * .5 + .010
CAMERA_BRIDGE = 'm1_rgbd_bridge'
DETECTOR = 'cargo_detector'
VISION_WAIT_S = 60.
DETECTOR_PREWARM_S = 30.
CAMERA_TOPICS = (
    ('/training/camera/image', 'sensor_msgs/msg/Image', 'gz.msgs.Image'),
    ('/training/camera/depth_image', 'sensor_msgs/msg/Image', 'gz.msgs.Image'),
    ('/training/camera/camera_info', 'sensor_msgs/msg/CameraInfo', 'gz.msgs.CameraInfo'),
)
WHEELS = [p + '_wheel_joint' for p in ('front_left', 'rear_left', 'front_right', 'rear_right')]
ARM = [f'arm_{i}_joint' for i in range(1, 5)]
MS = 1_000_000
# Pinned cargo_detector uses a 0.025s RGB/depth synchronization window.
RGBD_PAIR_SLOP_NS = 25 * MS


class LocalOpticalAmbiguity(ValueError):
    """An authenticated ambiguous frame with a valid stock Target."""


class MissingLocalRenewal(ValueError):
    """The command lease or its last optical source expired without renewal."""


class ExpiredParkedOptical(ValueError):
    """A complete stationary re-lock row failed only its original age limit."""

    def __init__(self, reason, identity):
        super().__init__(reason)
        self.identity = identity


def ns(t):
    return t.sec * 1_000_000_000 + t.nanosec


def fresh(now, stamp, limit):
    return stamp > 0 and 0 <= now - stamp < limit * MS


class BoundFace(NamedTuple):
    rgb_ns: int
    descriptor_sha256: str
    raster_sha256: str
    pose: tuple
    crop: tuple
    bbox: tuple
    target: tuple
    k: tuple
    translation: tuple
    rotation: tuple
    depth_bigendian: bool
    raster: bytes

    def identity(self):
        return dict(rgb_ns=self.rgb_ns, descriptor_sha256=self.descriptor_sha256,
                    raster_sha256=self.raster_sha256)


class FaceSeal(NamedTuple):
    run_id: str
    sim_ns: int
    rx_ns: int
    frames: tuple


def fit_sealed_faces(seal):
    """Nominal geometry from immutable captures after the ROS run has ended."""
    started = monotonic_ns()
    require(type(seal) is FaceSeal and type(seal.frames) is tuple and
            all(type(frame) is BoundFace and type(frame.raster) is bytes for frame in seal.frames),
            'invalid_stationary_face_seal')
    stamps = [frame.rgb_ns for frame in seal.frames]
    require(len(stamps) == 3 and stamps[0] < stamps[1] < stamps[2] <= seal.sim_ns
            and started > seal.rx_ns, 'invalid_stationary_face_seal')
    import numpy as np
    from m1_face_support import inspect_selected_faces

    faces, results = [], []
    for frame in seal.frames:
        x0, y0, x1, y1 = frame.crop
        n = (x1-x0)*(y1-y0)
        require(hashlib.sha256(frame.raster).hexdigest() == frame.raster_sha256,
                'sealed_face_raster_changed')
        depth = np.frombuffer(frame.raster, dtype='>f4' if frame.depth_bigendian else '<f4',
                              offset=3*n).reshape(y1-y0, x1-x0).astype(np.float32, copy=False)
        obs = inspect_selected_faces(depth, bbox_px=frame.bbox, target_xyz_m=frame.target,
                                     k=frame.k, translation_m=frame.translation,
                                     rotation=frame.rotation, origin_px=(x0, y0))
        front, top = obs['front'], obs['top']
        faces.append((wrap(front['inward_yaw_rad']+frame.pose[2]), top['observed_z_median_m'],
                      Mission.local_map_point(frame.pose, front['sample_center_xyz_m'])))
        results.append(dict(**frame.identity(), pose=frame.pose, geometry=obs))
    spread = dict(
        azimuth_rad=max(abs(wrap(a[0]-b[0])) for a in faces for b in faces),
        top_height_m=max(a[1] for a in faces)-min(a[1] for a in faces),
        front_center_m=max(dist(a[2], b[2]) for a in faces for b in faces))
    require(spread['azimuth_rad'] <= .08 and spread['top_height_m'] <= .012
            and spread['front_center_m'] <= .020, 'stationary_face_views_disagree')
    return dict(face_geometry_observed=True, face_source_stamps=stamps, face_nominal_spread=spread,
                face_geometry_scope='nominal_only_no_motion_authority',
                face_geometry_analysis=dict(analysis_after_seal=True, run_id=seal.run_id,
                                            seal_sim_ns=seal.sim_ns, seal_rx_ns=seal.rx_ns,
                                            started_rx_ns=started, finished_rx_ns=monotonic_ns(),
                                            frames=results))


def stop_process(proc):
    if proc.poll() is not None:
        return
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=6)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue
    raise RuntimeError('child shutdown timeout')


def launch(stack, out, name, *args, cwd=None, env=None):
    mode = 'a' if name == 'camera' and (out / (name + '.log')).exists() else 'x'
    log = stack.enter_context((out / (name + '.log')).open(mode))
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, cwd=cwd, env=env)
    stack.callback(stop_process, proc)
    return proc


def stock_profile(out, *, light_rgbd=False, passive_odom=False):
    # Expand the stock model only into this run's local description. Enable
    # measured post-limiter output and reduce the real RGB-D render cadence.
    source = ROOT / 'src/training_control'
    robot = (source / 'urdf/controlled_robot.urdf.xacro').read_text()
    params = yaml.safe_load((source / 'config/controllers.yaml').read_text())
    if os.getenv('M1_LOCAL_MODE') in ('dock', 'pick', 'deliver', 'deliver_all'):
        # A 20 ms period keeps every fifth JSB sample aligned with the
        # 10 Hz lidar while giving the Gazebo /clock bridge two cycles.
        manager = params['controller_manager']['ros__parameters']
        require(manager['update_rate'] == 100, 'unexpected_controller_rate')
        manager['update_rate'] = 50
    base = params['base_controller']['ros__parameters']
    base['publish_limited_velocity'] = True
    if passive_odom:
        require(base['enable_odom_tf'] is True and base['odom_frame_id'] == 'odom' and
                base['base_frame_id'] == 'base_footprint', 'unexpected_stock_odom_config')
        base['enable_odom_tf'] = False
    local = out / 'm1_controllers.yaml'
    local.write_text(yaml.safe_dump(params, sort_keys=False))
    token = '$(find training_control)/config/controllers.yaml'
    require(robot.count(token) == 1, 'unexpected_xacro')
    profile = out / 'm1.urdf.xacro'
    profile.write_text(robot.replace(token, str(local)))
    description = xacro.process_file(str(profile), mappings={'sensors': 'true'})
    matches = [sensor for sensor in description.getElementsByTagName('sensor')
               if sensor.getAttribute('name') == 'training_rgbd']
    require(len(matches) == 1 and matches[0].getAttribute('type') == 'rgbd_camera',
            'unexpected_rgbd_sensor')
    rates = [child for child in matches[0].childNodes
             if child.nodeType == child.ELEMENT_NODE and child.tagName == 'update_rate']
    require(len(rates) == 1 and len(rates[0].childNodes) == 1 and
            rates[0].firstChild.nodeType == rates[0].TEXT_NODE and
            rates[0].firstChild.data.strip() == '15', 'unexpected_rgbd_rate')
    rates[0].firstChild.data = '10'
    if light_rgbd:
        def element(parent, tag):
            found = [c for c in parent.childNodes
                     if c.nodeType == c.ELEMENT_NODE and c.tagName == tag]
            require(len(found) == 1, 'unexpected_rgbd_' + tag)
            return found[0]

        camera = element(matches[0], 'camera')
        image = element(camera, 'image')
        # Resize the native camera (not a downstream ROS republisher).
        # Same aspect/FOV, original RGB/depth formats and Gazebo intrinsics.
        for tag, stock, small in (('width', '640', '480'), ('height', '360', '270')):
            axis = element(image, tag)
            require(len(axis.childNodes) == 1 and axis.firstChild.nodeType == axis.TEXT_NODE
                    and axis.firstChild.data.strip() == stock, 'unexpected_rgbd_' + tag)
            axis.firstChild.data = small
    profile.write_text(description.toxml())
    return profile


class ObservationTape:
    """Keep disk writes and JSON encoding off the serialized control loop."""
    def __init__(self, path):
        self.stream = path.open('x', encoding='utf-8', buffering=1)
        self.rows = Queue(maxsize=4096)
        self.error = None
        self.worker = Thread(target=self._drain, name='m1-observations', daemon=True)
        self.worker.start()

    def _drain(self):
        try:
            with self.stream:
                while (row := self.rows.get()) is not None:
                    print(json.dumps(row, allow_nan=False), file=self.stream)
        except Exception as error:
            self.error = self.error or ('observation_tape_write_failed', error)

    def check(self):
        if self.error is not None:
            reason, error = self.error
            raise RuntimeError(reason) from error

    def require_capacity(self):
        self.check()
        if self.rows.full():
            self.error = ('observation_tape_backlog', Full())
            self.check()

    def submit(self, row):
        self.check()
        try:
            self.rows.put_nowait(row)
        except Full as error:
            self.error = self.error or ('observation_tape_backlog', error)
            self.check()

    def close(self):
        # ExitStack reaches this only after final zero and stopping the ROS
        # children; waiting for disk is never part of motion authority.
        if self.worker.is_alive():
            try:
                self.rows.put(None, timeout=1.)
            except Full as error:
                self.error = self.error or ('observation_tape_shutdown_timeout', error)
            self.worker.join(timeout=5.)
        require(not self.worker.is_alive(), 'observation_tape_shutdown_timeout')
        self.check()


class Mission(Node):
    """One serialized DDS consumer and one final TwistStamped writer."""
    def __init__(self, out, stack, target_class='tool'):
        super().__init__('m1_tool')
        self.target_class = target_class
        self.arm_task = self.transport = None
        profile = None
        if os.getenv('M1_LOCAL_MODE') in ('pick', 'deliver', 'deliver_all'):
            from rclpy.parameter import Parameter
            result, = self.set_parameters([Parameter('use_sim_time', value=True)])
            require(result.successful, 'arm_sim_clock_unavailable')
        if os.getenv('M1_LOCAL_MODE') in ('search', 'dock', 'pick', 'deliver', 'deliver_all'):
            from m1_carry import speed_profile
            from m1_transport import ReturnTransit, StowedTransit, Transport, Withdrawal
            profile = speed_profile()
            self.transport_type = Transport
            self.transit_type = StowedTransit
            self.withdrawal_type = Withdrawal
            self.return_type = ReturnTransit
            # Page in LAPACK before any live pose or motion lease exists.
            import numpy as np
            basis = np.eye(3)
            np.linalg.svd(basis, compute_uv=False)
            np.linalg.lstsq(basis, np.zeros(3), rcond=None)
        self.out, self.stack = out, stack
        self.trace = ObservationTape(out / 'observations.jsonl')
        stack.callback(self.trace.close)
        self.executor_loop = SingleThreadedExecutor()
        self.executor_loop.add_node(self)
        self.children = {}
        self.summary = dict(scope='entrance_to_tool_observation', target_class=target_class,
                            mission_complete=False, navigation=False, visual_lock=False)
        if profile is not None:
            self.summary['speed_profile'] = profile
        self.sim = self.clock_rx = self.valid_rx = self.checked = self.last_write = 0
        self.active = False
        self.camera_holding = False
        self.local_opt = os.environ.get('M1_VISUAL_ALIGN') == '1'
        self.face_stage = {'1': 'after_forward', 'nav_view': 'nav_view',
                           'predock': 'predock'}.get(os.environ.get('M1_FACE_OBSERVE'))
        self.predock_scope = self.predock_transit = False
        self.predock_scan, self.predock_meter, self.predock_deadline = None, None, None
        self.predock_first_optic, self.predock_first_written = None, False
        self.face_out = self.out / 'tool-face' if self.face_stage else None
        self.rack_search = os.environ.get('M1_RACK_SEARCH') == '1'
        self.front_rack = os.environ.get('M1_RACK_FRONT_VIEW') == '1'
        self.local_mode = os.environ.get('M1_LOCAL_MODE', '')
        require(not self.local_mode or (self.front_rack and self.local_mode in ('stationary', 'rack', 'search', 'dock', 'pick', 'deliver', 'deliver_all')),
                'unsupported_local_profile')
        self.rack_probe = None
        self.docking = None
        self.wall_tracking = False
        self.parked_gap = None
        self.wall_interruption = None
        self.apron_calibration = os.environ.get('M1_APRON_CALIBRATION') == '1'
        self.passive_odom = os.environ.get('M1_PASSIVE_ODOM') == '1'
        self.passive_amcl_omni = os.environ.get('M1_PASSIVE_AMCL_OMNI') == '1'
        require(not self.front_rack or (self.rack_search and self.local_opt and self.passive_odom
                and self.passive_amcl_omni and self.face_stage is None and not self.apron_calibration),
                'bad_first_front_rack_profile')
        require(not self.passive_odom or self.apron_calibration or self.front_rack,
                'passive_odom_requires_bounded_profile')
        require(not self.passive_amcl_omni or self.passive_odom, 'passive_amcl_omni_requires_passive')
        if self.passive_amcl_omni:
            self.summary['passive_amcl_omni'] = False
        if self.passive_odom:
            self.passive_run, self.passive_key = secrets.token_hex(16), secrets.token_bytes(32)
            self.passive_health, self.passive_tf = deque(maxlen=12), deque(maxlen=12)
            self.passive_tf_gids = {}
            self.passive_map_tf = self.passive_suppressed = False
            self.passive_stock_odom = self.passive_motion = None
            self.passive_veto = False
            self.summary.update(passive_odom_opt_in=True, passive_odom_ready=False)
        require(not self.apron_calibration or not (self.rack_search or self.local_opt or self.face_stage),
                'bad_apron_calibration_profile')
        self.rack_targets, self.rack_advance, self.rack_deadline = {}, None, None
        self.rack_advance_veto = None
        require(not self.rack_search or (self.local_opt and self.face_stage is None), 'bad_rack_search_profile')
        require(self.face_out is None or self.local_opt, 'stationary_face_requires_exact_rgbd')
        self.face_stop = None
        self.local_phase = None
        self.local_stop_only = self.local_recovering = False
        self.local_turn_sign = 0
        self.local_fixes, self.lock_receipts, self.target_confidence = {}, {}, {}
        self.lock_watermark = self.target_watermark = 0
        self.lock_key = secrets.token_bytes(32) if self.local_opt else None
        self.vision_floor_ns = None
        self.feedback_strict = False
        self.stow_stop = None
        self.stow_duplicate_skipped = False
        self.boot_joint_previous = None
        self.boot_joint_duplicate_skipped = False
        self.threshold = 1.
        self.sealed = None
        self.pair = self.pending = self.zero = None
        self.gids = {}
        self.scans, self.poses = {}, {}
        self.targets = []
        self.telemetry = {k: deque(maxlen=12) for k in ('joint', 'output')}
        self.local_wheel_angles = deque(maxlen=self.telemetry['joint'].maxlen)
        self.still = []
        self.grid = Grid(config(), 1.)
        self.command = self.create_publisher(TwistStamped, CMD, 1)
        self.create_subscription(Clock, '/clock', self.clock_event, qos_profile_sensor_data)
        self.create_subscription(Bool, VALID, self.valid_event, 1)
        self.create_subscription(PoseStamped, POSE, self.pose_event, 4)
        self.create_subscription(LaserScan, SCAN, self.scan_event, 4)
        self.create_subscription(JointState, '/joint_states', self.joint_event, qos_profile_sensor_data)
        self.create_subscription(TwistStamped, CMD + '_out', self.output_event, qos_profile_sensor_data)
        self.create_subscription(Bool, '/suction/sealed', self.seal_event,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Target, TARGET, self.target_event, 4)
        if self.local_opt:
            self.create_subscription(String, LOCK_RECEIPT, self.local_receipt, 4)
        if self.passive_odom:
            from nav_msgs.msg import Odometry
            from tf2_msgs.msg import TFMessage

            self.passive_stock_sub = self.create_subscription(
                Odometry, '/base_controller/odom', self.passive_stock_event, qos_profile_sensor_data)
            self.create_subscription(String, PASSIVE_HEALTH, self.passive_health_event, 12 if self.local_mode else 1)
            self.create_subscription(TFMessage, '/tf', self.passive_tf_event, qos_profile_sensor_data)
        if self.local_mode:
            from m1_live_wall import LiveWall
            self.rack_probe = LiveWall(self)
        if self.local_mode in ('pick', 'deliver', 'deliver_all'):
            # Load action types and subscribe before the time-critical loop.
            # No arm authority until the measured dock handoff.
            from m1_manipulation import Manipulation
            self.parked_arm = Manipulation(self, lambda reason: self.write(), self.record,
                                           execute=True, category=self.target_class)
        self.multi_bay = self.local_mode in ('search', 'dock', 'pick', 'deliver', 'deliver_all')

    def record(self, event, **values):
        self.trace.submit(dict(event=event, sim_ns=self.sim, rx_ns=monotonic_ns(), **values))

    def note_slow(self, phase, began):
        elapsed = monotonic_ns() - began
        if elapsed >= 80*MS:
            self.record('slow_supervisor_step', phase=phase, elapsed_ns=elapsed)

    def transport_speed_limits(self):
        tracker = getattr(self.transport, 'tracker', None)
        if tracker is not None and self.transport.moving and tracker.plan.speed_profile in ('p1', 'p2', 'p3'):
            return tracker.command_limits(self.pair[2][0])
        return MAX_SPEED, MAX_SPEED

    def write(self, v=0., w=0., *, passive_deadline=None):
        if self.local_mode == 'stationary':
            require(v == w == 0., 'stationary_motion_forbidden')
        min_v = -MAX_SPEED if (self.transport is not None and getattr(self.transport, 'allow_reverse', False)) else 0.
        max_v, _ = self.transport_speed_limits() if v or w else (MAX_SPEED, MAX_SPEED)
        require(isfinite(v) and isfinite(w) and min_v <= v <= max_v and abs(w) <= MAX_TURN, 'bad_velocity')
        if v or w:
            if self.transport is not None:
                self.transport.verify(v, w)
            else:
                require(self.arm_task is None, 'base_motion_during_pick')
            require(not self.camera_holding, 'motion_while_camera_holding')
            require(not self.local_stop_only and not self.local_recovering,
                    'motion_after_local_optical_veto')
            self.local_velocity_check(v, w)
            self.trace.require_capacity()
        # Sending zero is never conditional on logging availability.
        msg = TwistStamped()
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(self.sim, 10**9)
        msg.header.frame_id = 'base_footprint'
        msg.twist.linear.x, msg.twist.angular.z = v, w
        first_optical = rack_exit = None
        if (v or w) and self.rack_search:
            if self.docking is not None:
                require(self.local_mode in ('dock', 'pick', 'deliver', 'deliver_all') and self.summary['navigation']
                        and self.summary['visual_lock'] and self.rack_advance is None, 'bad_dock_state')
                self.docking.verify_command(v, w)
            elif self.front_rack and self.transport is None:
                require(self.rack_advance is None and not self.summary['navigation'],
                        'front_rack_no_movement_after_first_view')
            if self.rack_advance is not None:
                rack_exit = self.rack_alternate_source()
            now = monotonic_ns()
            require(self.rack_deadline is not None and now/1e9 < self.rack_deadline,
                    'rack_deadline_before_command')
            if rack_exit is not None:
                require(fresh(self.sim, rack_exit['rgb_ns'], 250) and all(fresh(now, rack_exit[k], 250)
                        for k in ('paired_rx_ns','target_rx_ns','witness_rx_ns','pose_rx_ns')),
                        'rack_alternate_not_authorized')
        if self.predock_transit and (v or w):
            if not self.predock_first_written:
                first_optical = self.predock_first_motion_source()
                stamp, _, _ = self.guard()
                require(self.predock_scan_current(stamp), 'predock_no_current_scan')
            now = monotonic_ns()
            require(self.predock_scope and self.predock_deadline is not None
                    and now/1e9 < self.predock_deadline, 'predock_deadline_before_command')
            if first_optical is not None:
                rgb, depth, paired_rx, info, target_rx, witness_rx, pose_rx = first_optical
                require(fresh(self.sim, rgb, 250) and
                        all(fresh(now, t, 250) for t in (paired_rx, target_rx, witness_rx, pose_rx)),
                        'predock_first_optical_expired')
        passive = None
        if self.passive_odom and (v or w):
            require(not self.passive_veto, 'passive_odom_motion_veto')
            self.passive_monitor()
            passive = self.passive_current(require_amcl=True)
            self.passive_monitor()
            now = monotonic_ns()
            require(passive is not None and self.passive_fresh(passive,now),
                    'missing_current_passive_odom')
            require(passive_deadline is not None and now < passive_deadline,
                    'passive_odom_command_deadline')
            require(self.pair and fresh(self.sim,self.pair[0],250) and fresh(now,self.pair[1],250)
                    and fresh(now,self.valid_rx,250), 'passive_odom_localization_expired')
            self.recent('output',now)
            if self.local_mode in ('rack', 'search', 'dock', 'pick', 'deliver', 'deliver_all'):
                require(self.wall_tracking and self.rack_probe.current(self.pair[0], now),
                        'expired_wall_command')
        self.command.publish(msg)
        self.last_write = monotonic_ns()
        if self.passive_odom:
            self.passive_motion = passive  # zero withdraws, actual nonzero binds
        if passive is not None:
            self.record('passive_odom_authority', **self.passive_evidence(passive),
                        p11_stamp_ns=self.pair[0], p11_rx_ns=self.pair[1], p11_pose=self.pair[2],
                        command_rx_ns=self.last_write, v=v, w=w)
        if rack_exit is not None:
            self.rack_advance = None
            self.record('rack_first_alternate_motion_empty', **rack_exit,
                        command_rx_ns=self.last_write, v=v, w=w)
        if first_optical is not None:
            self.predock_first_written = True
            self.predock_first_optic = None
            self.record('predock_first_motion_optical', rgb_ns=rgb, depth_ns=depth, info_ns=info,
                        paired_rx_ns=paired_rx, target_rx_ns=target_rx, witness_rx_ns=witness_rx,
                        pose_rx_ns=pose_rx, scan_stamp_ns=self.predock_scan[0], scan_rx_ns=self.predock_scan[1],
                        command_rx_ns=self.last_write, v=v, w=w)
        self.record('cmd', v=v, w=w)

    def clock_event(self, msg):
        t = ns(msg.clock)
        require(t >= self.sim, 'clock_reset')
        if t > self.sim:
            self.sim, self.clock_rx = t, monotonic_ns()
            self.complete_pair()
            if self.predock_meter is not None:
                self.predock_account()

    def seal_event(self, msg):
        self.sealed = msg.data
        if self.arm_task and self.arm_task.stage in ('attaching', 'lifting', 'carrying', 'lowering'):
            require(self.sealed, 'unexpected_payload_loss')
        else:
            require(not self.sealed, 'unexpected_cargo')

    def valid_event(self, msg):
        self.valid_rx = monotonic_ns() if msg.data else 0
        self.record('valid', data=msg.data)
        if not self.valid_rx:
            self.scans.clear()
            self.poses.clear()
            self.pair = self.pending = None
            require(not self.active, 'localization_lost')
        else:
            self.complete_pair()

    def pose_event(self, msg):
        q, p = msg.pose.orientation, msg.pose.position
        require(msg.header.frame_id == 'map' and all(map(isfinite, (p.x, p.y, p.z))) and
                abs(hypot(q.x, q.y, q.z, q.w) - 1.) < .001, 'bad_pose')
        yaw = atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
        self.join(self.poses, ns(msg.header.stamp), (p.x, p.y, yaw))

    def scan_event(self, msg):
        # Veto a new obstacle immediately, even while waiting for its AMCL fix.
        received = monotonic_ns()
        transport = self.transport if self.transport is not None and self.transport.moving else None
        tracker = getattr(transport, 'tracker', None)
        nearest = scan_veto(msg, v_cap=tracker.v_cap if tracker is not None else MAX_SPEED)
        if transport is not None:
            transport.scan(ns(msg.header.stamp), msg.ranges)
        self.record('scan', stamp=ns(msg.header.stamp),
                    ranges=[v if isfinite(v) else None for v in msg.ranges])
        if self.face_stage == 'predock':
            self.predock_scan = (ns(msg.header.stamp), received, nearest)
        if self.predock_scope and nearest <= LOCAL_LIDAR_MIN:
            self.record('predock_obstacle_veto', stamp=ns(msg.header.stamp), nearest_m=nearest)
            raise ValueError('predock_live_obstacle')
        self.join(self.scans, ns(msg.header.stamp), nearest, received)

    def join(self, cache, stamp, value, received=None):
        now = monotonic_ns() if received is None else received
        require(stamp > 0 and (not cache or stamp > max(cache)), 'nonmonotonic_input')
        cache[stamp] = (now, value)
        if len(cache) > 5:
            del cache[min(cache)]
        if stamp in self.poses and stamp in self.scans:
            require(self.pending is None, 'overlapping_pair')
            self.pending = (stamp, now)
            self.complete_pair()

    def complete_pair(self):
        if self.pending is None:
            return
        stamp, since = self.pending
        pr, pose = self.poses[stamp]
        sr, nearest = self.scans[stamp]
        # P11 and our /clock callbacks have independent receipt order. Join
        # for at most 20ms without changing the original stamps or any TTL.
        if monotonic_ns() - since >= 20*MS:
            self.pending = None
            require(not self.active, 'clock_or_validity_join_timeout')
            return
        if stamp > self.sim or not self.valid_rx or abs(pr-self.valid_rx) > 100*MS:
            return
        self.pending = None
        require(not self.pair or self.pair[0] < stamp, 'replayed_pair')
        previous = self.pair
        self.pair = (stamp, min(pr, sr, self.valid_rx), pose)
        if self.local_opt:
            self.local_fixes[stamp] = (*self.pair, nearest)
            if len(self.local_fixes) > 8:
                del self.local_fixes[min(self.local_fixes)]
        self.record('pair', stamp=stamp, pose=pose, nearest_m=nearest,
                    pose_rx=pr, scan_rx=sr, valid_rx=self.valid_rx)
        if self.rack_probe and self.active:
            self.rack_probe.observe(stamp, pose, pr)
            if self.wall_tracking:
                fix = self.rack_probe.results[stamp]
                if (fix in ('no_exact_wheel', 'no_exact_cloud') and self.transport is not None
                        and self.transport.moving):
                    self.pair = previous
                    self.local_fixes.pop(stamp, None)
                    self.transport.withdraw(stamp, fix)
                    return
                if (fix in ('no_exact_wheel', 'no_exact_cloud') and self.camera_holding
                        and self.zero and self.zero['limited_ns'] and self.still
                        and self.passive_motion is None):
                    # Parked: discard an unjoined packet. Do not refresh the
                    # last valid pose, its TTL, or any optical lock from it.
                    self.pair = previous
                    self.local_fixes.pop(stamp, None)
                    self.targets.clear()
                    self.parked_gap = stamp
                    self.record('parked_missing_fix', stamp=stamp, reason=fix)
                    return
                if (fix in ('no_exact_wheel', 'no_exact_cloud') and self.docking
                        and self.arm_task is None):
                    if self.zero is None:
                        self.begin_stop()
                        self.docking.interrupted = True
                    self.pair = previous
                    self.local_fixes.pop(stamp, None)
                    self.targets.clear()
                    self.record('dock_missing_fix', stamp=stamp, reason=fix)
                    return
                if (fix in ('no_exact_wheel', 'no_exact_cloud') and self.wall_interruption is not None
                        and self.zero and self.rack_deadline and not self.summary['navigation']
                        and self.passive_motion is None):
                    # While zero is held, only a new complete pair can end the bounded recovery.
                    self.pair = previous
                    self.local_fixes.pop(stamp, None)
                    self.record('wall_hold_discarded', stamp=stamp)
                    return
                if (fix in ('no_exact_wheel', 'no_exact_cloud') and self.zero is None
                        and self.rack_deadline and not self.summary['navigation']
                        and self.wall_interruption is None):
                    # A missing sensor timestamp is a withdrawal, never a synthetic
                    # witness. Do not expose the rejected AMCL pair to guidance.
                    self.begin_stop()
                    self.wall_interruption = stamp
                    self.pair = previous
                    self.local_fixes.pop(stamp, None)
                    self.record('wall_withdrawal', stamp=stamp, reason=fix, zero=dict(self.zero))
                    return
                if isinstance(fix, str):
                    raise ValueError('wall_tracking_rejected:' + fix)
                self.parked_gap = None
                self.pair = (stamp, min(self.pair[1], fix.scan_ingress_ns), fix.map_xyyaw)
                self.local_fixes[stamp] = (*self.pair, nearest)
        if self.predock_meter is not None:
            self.predock_account()

    def allow_stow_duplicate(self, stamp, value):
        proof = self.stow_stop
        if (proof is None or self.active or self.stow_duplicate_skipped or not self.zero or
                self.zero['limited_ns'] != proof['limited_ns'] or not self.still or
                self.still[0] != proof['first_still_ns']):
            return False
        joint = self.telemetry['joint'][-1]
        limited = self.telemetry['output'][-1]
        now = monotonic_ns()
        return (joint[0] == stamp and limited[2] == (0., 0.) and
                all(fresh(self.sim, t, 120) and fresh(now, rx, 120)
                    for t, rx, _ in (joint, limited)) and
                all(max(map(abs, row[0])) <= .12 and max(map(abs, row[2])) <= .03
                    for row in (joint[2], value)) and
                all(abs(a-b) <= 1e-9 for old, new in zip(joint[2], value)
                    for a, b in zip(old, new)))

    def sample(self, label, stamp, value, *, wheel_positions=None):
        buf = self.telemetry[label]
        previous = buf[-1][0] if buf else None
        strict = self.feedback_strict or self.active or len(buf) >= 2
        if stamp <= 0 or (previous is not None and stamp <= previous):
            # Stock controller nodes can receive /clock later than this
            # supervisor at boot. A repeated time can have tiny changes
            # in holding joints; never count it or replace the first receipt.
            if not strict:
                startup_zero = stamp == 0 and previous is None
                duplicate = stamp > 0 and stamp == previous
                if duplicate and label == 'joint':
                    duplicate = all(max(map(abs, row[0])) <= .12 and
                                    max(map(abs, row[2])) <= .03
                                    for row in (buf[-1][2], value))
                elif duplicate:
                    duplicate = value == buf[-1][2]
                if startup_zero or duplicate:
                    self.record('startup_feedback_ignored', stream=label, stamp=stamp,
                                previous_stamp=previous, data=value)
                    return False
            # A single quiet duplicate may occur while the stock STOW
            # subprocess is starting. It is never counted as wheel evidence.
            if (strict and label == 'joint' and stamp > 0 and stamp == previous and
                    self.allow_stow_duplicate(stamp, value)):
                self.stow_duplicate_skipped = True
                self.record('stow_feedback_duplicate_ignored', stamp=stamp,
                            previous_rx_ns=buf[-1][1], data=value)
                return False
            details = {}
            if wheel_positions is not None:
                original = buf[-1] if buf else None
                wheels = self.local_wheel_angles[-1] if self.local_wheel_angles else None
                details = dict(
                    reason=('nonpositive_stamp' if stamp <= 0 else
                            'repeated_stamp' if stamp == previous else 'backward_stamp'),
                    previous_rx_ns=original[1] if original else None,
                    previous_data=original[2] if original else None,
                    previous_wheel_positions=(wheels[2] if wheels and original
                                              and wheels[:2] == original[:2] else None),
                    wheel_positions=[v if isfinite(v) else None for v in wheel_positions],
                    joint_graph_gid=self.gids.get('pub:/joint_states'))
            elif label == 'output' and buf:
                details = dict(previous_data=buf[-1][2], previous_rx_ns=buf[-1][1],
                               output_graph_gid=self.gids.get('pub:' + CMD + '_out'),
                               clock_rx_ns=self.clock_rx)
            self.record('feedback_stamp_rejected', stream=label, stamp=stamp,
                        previous_stamp=previous, strict=strict, data=value, **details)
            raise ValueError('nonmonotonic_' + label)
        buf.append((stamp, monotonic_ns(), value))
        if self.active or self.zero is not None:
            self.record(label, stamp=stamp, data=value)
        return True

    def boot_joint_source(self, msg, stamp):
        if (not self.local_opt or self.boot_joint_duplicate_skipped or self.active
                or self.feedback_strict or self.last_write or self.zero is not None
                or 'gazebo' not in self.children or stamp <= 0 or stamp != self.sim
                or len(msg.name) != len(WHEELS) + len(ARM) or len(msg.header.frame_id) > 128):
            return None
        # Jazzy's Python callback lacks a per-packet GID. This is evidence
        # of the exact sole stock graph endpoint in the isolated run only.
        if not self.endpoint('/joint_states', 'joint_state_broadcaster', 'sensor_msgs/msg/JointState'):
            return None
        return self.gids['pub:/joint_states'], msg.header.frame_id, tuple(msg.name)

    def ignore_boot_joint_duplicate(self, stamp, value, wheels, source):
        buf = self.telemetry['joint']
        if source is None or len(buf) < 2:
            return False
        original, now = buf[-1], monotonic_ns()
        if (stamp != original[0] or self.boot_joint_previous != (*original[:2], source)
                or original[1] >= now or not fresh(now, original[1], 20)
                or not fresh(now, self.clock_rx, 120)
                or not self.local_wheel_angles or self.local_wheel_angles[-1][:2] != original[:2]):
            return False
        old_position = (*self.local_wheel_angles[-1][2], *original[2][1])
        new_position = (*wheels, *value[1])
        old_rate = (*original[2][0], *original[2][2])
        new_rate = (*value[0], *value[2])
        if (not all(map(isfinite, old_position + new_position + old_rate + new_rate))
                or max(map(abs, old_rate + new_rate)) > 1e-6
                or any(abs(a-b) > 1e-12 for a, b in zip(old_position + old_rate, new_position + new_rate))):
            return False
        self.boot_joint_duplicate_skipped = True
        self.record('boot_joint_duplicate_ignored', stamp=stamp, previous_rx_ns=original[1],
                    joint_graph_gid=source[0], names=(*WHEELS, *ARM), previous_positions=old_position,
                    positions=new_position, previous_rates=old_rate, rates=new_rate)
        return True

    def joint_event(self, msg):
        require(len(set(msg.name)) == len(msg.name) == len(msg.position) == len(msg.velocity),
                'invalid_joint_feedback')
        idx = [msg.name.index(key) for key in WHEELS + ARM]
        q = [msg.position[i] for i in idx[4:]]
        dq = [msg.velocity[i] for i in idx[4:]]
        rates = [msg.velocity[i] for i in idx[:4]]
        require(all(map(isfinite, rates + q + dq)), 'invalid_joint_values')
        stamp = ns(msg.header.stamp)
        wheels = (tuple(msg.position[i] for i in idx[:4])
                  if self.local_opt or self.apron_calibration else None)
        value = rates, q, dq
        source = self.boot_joint_source(msg, stamp) if wheels is not None else None
        if source is not None and self.ignore_boot_joint_duplicate(stamp, value, wheels, source):
            return
        if not self.sample('joint', stamp, value, wheel_positions=wheels):
            return
        if wheels is not None:
            require(all(map(isfinite, wheels)), 'invalid_local_wheel_positions')
            rx = self.telemetry['joint'][-1][1]
            self.local_wheel_angles.append((stamp, rx, wheels))
            if self.predock_meter is not None:
                self.predock_account()
            self.boot_joint_previous = (stamp, rx, source) if source is not None else None
        if self.active and not self.arm_moving():
            require(stowed(q, dq), 'lost_joint_hold')
        if self.camera_holding:
            require(max(map(abs, rates)) <= .12, 'camera_wheel_motion')
        if self.zero and self.zero['limited_ns'] and stamp > self.zero['limited_ns']:
            rx = self.telemetry['joint'][-1][1]
            require(rx > self.zero['limited_rx_ns'], 'pre_zero_feedback')
            if max(map(abs, rates)) <= .12:
                if self.still and stamp - self.still[-1] > 120*MS:
                    self.still.clear()
                self.still.append(stamp)
            else:
                self.still.clear()

    def output_event(self, msg):
        v, w = msg.twist.linear.x, msg.twist.angular.z
        min_v = -MAX_SPEED if (self.transport is not None and getattr(self.transport, 'allow_reverse', False)) else 0.
        max_v, sweep_cap = self.transport_speed_limits() if v or w else (MAX_SPEED, MAX_SPEED)
        require(min_v <= v <= max_v and abs(w) <= MAX_TURN and
                all(a == 0. for a in (msg.twist.linear.y, msg.twist.linear.z,
                                     msg.twist.angular.x, msg.twist.angular.y)),
                'bad_controller_output')
        tracker = getattr(self.transport, 'tracker', None)
        if (v or w) and tracker is not None and tracker.plan.speed_profile in ('p1', 'p2', 'p3'):
            require(v+tracker.plan.turn_radius*abs(w) <= sweep_cap+1e-10, 'bad_controller_output')
        if self.camera_holding:
            require(abs(v) + abs(w) < 1e-8, 'camera_controller_motion')
        self.local_velocity_check(v, w)
        stamp = ns(msg.header.stamp)
        if not self.sample('output', stamp, (v, w)):
            return
        if self.zero and stamp > self.zero['command_ns']:
            rx = self.telemetry['output'][-1][1]
            # Also require a new local clock callback after publication.
            # A previously queued limited output alone is not a stop proof.
            if abs(v) + abs(w) < 1e-8:
                if (not self.zero['limited_ns'] and
                        rx > self.clock_rx > self.zero['command_rx_ns'] and
                        self.sim > self.zero['command_ns']):
                    self.zero.update(limited_ns=stamp, limited_rx_ns=rx)
            else:
                require(not self.zero['limited_ns'], 'controller_rebound')

    def feedback_at_clock(self, label):
        for sample in reversed(self.telemetry[label]):
            if sample[0] <= self.sim:
                return sample
        raise ValueError('missing_' + label)

    def recent(self, label, now):
        stamp, rx, data = self.feedback_at_clock(label)
        require(fresh(self.sim, stamp, 120) and fresh(now, rx, 120), 'stale_' + label)
        return data

    def endpoint(self, topic, owner, typ, subscriber=False):
        rows = (self.get_subscriptions_info_by_topic(topic) if subscriber else
                self.get_publishers_info_by_topic(topic))
        require(len(rows) <= 1, 'competing_endpoint:' + topic)
        if not rows:
            return False
        row = rows[0]
        key = ('sub:' if subscriber else 'pub:') + topic
        gid = bytes(row.endpoint_gid).hex()
        # Jazzy rclpy exposes GIDs through graph endpoints. Pin this
        # singleton for the complete attempt, including the stop interval.
        if row.node_name == '_NODE_NAME_UNKNOWN_' and key not in self.gids:
            return False
        require((row.node_namespace, row.node_name, row.topic_type) == ('/', owner, typ)
                and gid and int(gid, 16) > 0, 'wrong_endpoint:' + key + ':' + row.node_name)
        if key not in self.gids:
            self.record('endpoint', key=key, node=owner, gid=gid, type=typ)
            self.gids[key] = gid
        require(self.gids[key] == gid, 'replaced_endpoint:' + key)
        return True

    def exclusive(self):
        twist = 'geometry_msgs/msg/TwistStamped'
        return (self.endpoint(CMD, self.get_name(), twist) and
                self.endpoint(CMD, 'base_controller', twist, subscriber=True) and
                self.command.get_subscription_count() == 1 and
                self.endpoint(CMD + '_out', 'base_controller', twist) and
                self.endpoint('/joint_states', 'joint_state_broadcaster', 'sensor_msgs/msg/JointState') and
                self.endpoint('/suction/sealed', 'training_suction', 'std_msgs/msg/Bool') and
                self.endpoint(POSE, 'lidar_localization', 'geometry_msgs/msg/PoseStamped') and
                self.endpoint(VALID, 'lidar_localization', 'std_msgs/msg/Bool') and
                self.endpoint(SCAN, 'lidar_localization', 'sensor_msgs/msg/LaserScan') and
                self.endpoint('/clock', 'ros_gz_bridge', 'rosgraph_msgs/msg/Clock'))

    def arm_moving(self):
        if self.arm_task is None or self.arm_task.stage == 'idle':
            return False
        if self.transport is not None and self.transport.moving:
            self.transport.hold()
            return True
        require(self.local_mode in ('pick', 'deliver', 'deliver_all') and self.arm_task.stage != 'fault'
                and self.camera_holding and self.zero and self.zero['limited_ns']
                and self.passive_motion is None and self.still, 'pick_stop_or_arm_lost')
        return True

    def guard(self, *, require_pair=True, now=None):
        self.trace.check()
        now = monotonic_ns() if now is None else now
        require(fresh(now, self.clock_rx, 120) and self.valid_rx and fresh(now, self.valid_rx, 250)
                and (self.sealed is False or (self.arm_moving() and self.arm_task.stage in
                     ('attaching', 'lifting', 'carrying', 'lowering', 'releasing'))) and self.pair, 'invalid_clock_pose_or_seal')
        stamp, rx, pose = self.pair
        if require_pair:
            require(fresh(self.sim, stamp, 250) and fresh(now, rx, 250), 'expired_sensor_pair')
        else:
            require(self.zero is not None, 'cannot_skip_pair_for_motion')
        rates, q, dq = self.recent('joint', now)
        if not self.arm_moving():
            require(stowed(q, dq), 'stow_not_held')
        self.recent('output', now)
        if now - self.checked >= 20*MS:
            try:
                require(self.exclusive(), 'controller_or_sensor_conflict')
            finally:
                self.note_slow('endpoint_graph', now)
            self.checked = now
        return stamp, pose, rates

    def wait_for(self, ready, timeout, failure, *, require_pair=True, camera_monitor=None):
        end = monotonic() + timeout
        while rclpy.ok() and monotonic() < end:
            began = monotonic_ns()
            try:
                wait = self.passive_poll_interval() if self.passive_odom else .01
                self.executor_loop.spin_once(timeout_sec=wait)
                if self.passive_odom:
                    self.passive_monitor()
            except BaseException:
                if self.passive_odom and self.passive_motion is not None:
                    self.passive_veto = True
                    self.write()
                raise
            finally:
                self.note_slow('spin_once', began)
            if self.active:
                self.complete_pair()
                if camera_monitor is None:
                    self.guard(require_pair=require_pair)
                else:
                    camera_monitor()
            elif self.zero and monotonic_ns() - self.checked >= 20*MS:
                require(self.exclusive(), 'startup_controller_conflict')
                self.checked = monotonic_ns()
            for name, proc in self.children.items():
                require(proc.poll() is None, name + '_exited')
            began = monotonic_ns()
            try:
                if ready():
                    return
            finally:
                self.note_slow('phase_predicate', began)
        raise RuntimeError(failure)

    def start(self, name, *args, cwd=None, env=None):
        self.children[name] = launch(self.stack, self.out, name, *args, cwd=cwd, env=env)

    def stop_camera_bridge(self):
        proc = self.children.pop('camera', None)
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGINT)
            self.wait_for(lambda: proc.poll() is not None and not any(
                self.count_publishers(t) for t, _, _ in CAMERA_TOPICS),
                10., 'camera_bridge_stop_timeout', require_pair=False)
        for topic, _, _ in CAMERA_TOPICS:
            self.gids.pop('pub:' + topic, None)
        self.vision_floor_ns = None
        self.targets.clear()
        self.record('camera_bridge_stopped')
        self.wait_for(lambda: self.rack_probe.current(self.pair[0], monotonic_ns()),
                      3., 'camera_stop_fresh_fix_timeout', require_pair=False)

    def finish_delivery_camera(self):
        # RGB-D is only authorized for the approach. Stop the dedicated
        # bridge asynchronously, retaining the stack-owned cleanup handle.
        require(self.local_mode in ('deliver', 'deliver_all') and self.camera_holding and self.zero
                and self.passive_motion is None and self.arm_task.stage == 'approaching'
                and self.summary['pickup_authorized'], 'premature_camera_shutdown')
        proc = self.children['camera']
        require(proc.poll() is None, 'camera_exited')
        os.killpg(proc.pid, signal.SIGINT)
        self.children.pop('camera')
        for topic, _, _ in CAMERA_TOPICS:
            self.gids.pop('pub:' + topic, None)
        self.vision_floor_ns = None
        self.targets.clear()
        self.record('delivery_camera_stop_requested')

    def set_detector_class(self, category):
        from rcl_interfaces.msg import Parameter as ParamMsg, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParameters

        client = self.create_client(SetParameters, f'/{DETECTOR}/set_parameters')
        try:
            self.wait_for(lambda: client.service_is_ready(), 5., 'detector_param_service_unavailable',
                          require_pair=False)
            req = SetParameters.Request(parameters=[
                ParamMsg(name='target_class', value=ParameterValue(
                    type=ParameterType.PARAMETER_STRING, string_value=category))
            ])
            fut = client.call_async(req)
            self.wait_for(fut.done, 5., 'detector_class_switch_timeout', require_pair=False)
            res = fut.result()
            require(res and res.results and res.results[0].successful, 'detector_class_switch_rejected')
        finally:
            self.destroy_client(client)
        self.target_class = category
        self.rack_targets.clear()
        self.targets.clear()
        if self.local_opt:
            self.lock_receipts.clear()
            self.target_confidence.clear()
        self.record('detector_class_switched', category=category)

    def detector_ready(self):
        return (self.endpoint(TARGET, DETECTOR, 'training_vision/msg/Target') and
                (not self.local_opt or self.endpoint(LOCK_RECEIPT, DETECTOR, 'std_msgs/msg/String')) and
                all(self.endpoint(topic, DETECTOR, typ, subscriber=True)
                    for topic, typ, _ in CAMERA_TOPICS))

    def prewarm_detector(self):
        # Load stock CPU weights before Gazebo or its RGB-D renderer exists.
        # With M1 opt-in, these endpoints follow its real first prediction.
        began = monotonic()
        require(not self.children and not self.active and not self.sim,
                'detector_prewarm_out_of_order')

        def require_cold_camera():
            require(not self.sim and not any(self.count_publishers(topic)
                                            for topic, _, _ in CAMERA_TOPICS),
                    'premature_camera_or_sim')

        def ready():
            require_cold_camera()
            return self.detector_ready()

        require_cold_camera()
        require(not self.count_publishers(TARGET), 'premature_detector')
        model = ROOT / 'vision/runs/formal'
        weights = model / 'fit/weights/best.pt'
        require(hashlib.sha256(weights.read_bytes()).hexdigest() ==
                (model / 'best.pt.sha256').read_text().split()[0], 'weights_changed')
        self.threshold = json.loads((model / 'experiment.json').read_text())[
            'validation_operating_confidence']
        python = os.environ.get('M1_YOLO_PYTHON', sys.executable)
        # Ultralytics initializes a relative runs directory even with saving
        # disabled. Keep that output off the read-only model/source mount.
        detector_work = self.out / 'detector-work'
        detector_work.mkdir(mode=0o700)
        # Ephemeral only, no argument/ROS parameter, file, log, or environment
        # mutation of the parent. The detector removes it from its environment.
        detector_env = (dict(os.environ, M1_OPTICAL_RECEIPT_KEY=self.lock_key.hex())
                        if self.local_opt else None)
        if detector_env is not None:
            detector_env.pop('M1_FACE_SINK', None)
            if self.face_out is not None:
                self.face_out.mkdir(mode=0o700)
                detector_env['M1_FACE_SINK'] = str(self.face_out)
        self.record('detector_start')
        self.start('detector', 'ros2', 'run', '--prefix', python,
                   'training_vision', 'cargo_detector.py', '--ros-args', '-p', 'use_sim_time:=true',
                   '-p', 'target_class:=' + self.target_class, '-p', 'device:=cpu', '-p', 'weights:=' + str(weights),
                   '-p', 'confidence:=' + str(self.threshold), '-p', 'tracking_confidence:=0.07',
                   '-p', 'warm_predictor:=true',
                   *(('-p', 'short_motion_receipt:=true') if self.local_opt else ()),
                   cwd=detector_work, env=detector_env)
        elapsed = monotonic() - began
        self.wait_for(ready, DETECTOR_PREWARM_S - elapsed, 'detector_prewarm_timeout')
        elapsed = monotonic() - began
        require(elapsed < DETECTOR_PREWARM_S, 'detector_prewarm_timeout')
        self.vision_wait_s = VISION_WAIT_S - elapsed
        self.record('detector_prewarmed')

    def passive_stock_event(self, msg):
        pose, twist = msg.pose.pose, msg.twist.twist
        p, q, v, w = pose.position, pose.orientation, twist.linear, twist.angular
        require((msg.header.frame_id,msg.child_frame_id) == ('odom','base_footprint') and
                all(map(isfinite,(p.x,p.y,p.z,q.x,q.y,q.z,q.w,v.x,w.z))) and
                abs(hypot(q.x,q.y,q.z,q.w)-1.) < 1e-6, 'bad_stock_odom_at_passive_boot')
        stamp = ns(msg.header.stamp)
        if stamp > 0 and (not self.passive_stock_odom or stamp > self.passive_stock_odom[0]):
            self.passive_stock_odom = (stamp,monotonic_ns(),p.x,p.y,
                                       atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)),v.x,w.z)

    def passive_health_event(self, msg):
        received = monotonic_ns()
        require(len(msg.data) <= 2048, 'oversize_passive_odom_health')
        envelope = json.loads(msg.data)
        require(type(envelope) is dict and set(envelope) == {'body','mac'} and
                all(type(envelope[k]) is str for k in envelope), 'bad_passive_odom_envelope')
        body = envelope['body']
        require(hmac.compare_digest(hmac.digest(self.passive_key,body.encode(),'sha256').hex(),
                                    envelope['mac']), 'unauthenticated_passive_odom')
        row = json.loads(body)
        require(type(row) is dict and row.get('schema') == 'm1-passive-odom/v1' and
                row.get('run_id') == self.passive_run and row.get('authored_spawn') == list(AUTHORED_SPAWN)
                and row.get('odom_frame') == 'odom' and row.get('base_frame') == 'base_footprint',
                'wrong_passive_odom_run_or_frame')
        if row.get('state') == 'fault':
            self.record('passive_odom_fault', reason=str(row.get('reason'))[:128])
            raise ValueError('faulted_passive_odom')
        times = ('sequence','stamp_ns','joint_rx_ns','clock_ns','clock_rx_ns','issued_ns',
                 'graph_checked_ns')
        require(row.get('state') == 'ready' and all(type(row.get(k)) is int and row[k] > 0 for k in times)
                and row['joint_rx_ns'] <= row['issued_ns'] <= received
                and row['clock_rx_ns'] <= row['issued_ns']
                and row['stamp_ns'] <= row['clock_ns']
                and fresh(row['issued_ns'],row['graph_checked_ns'],20),
                'invalid_passive_odom_source_times')
        for key,count in (('wheel_positions',4),('odom_xyyaw',3)):
            vals = row.get(key)
            require(type(vals) is list and len(vals) == count and
                    all(type(x) in (int,float) and isfinite(x) for x in vals),
                    'bad_passive_odom_numeric_values')
        if self.passive_health:
            old = self.passive_health[-1][0]
            require(old['sequence'] < row['sequence'] and old['stamp_ns'] < row['stamp_ns']
                    and old['joint_rx_ns'] < row['joint_rx_ns'] and old['issued_ns'] < row['issued_ns'],
                    'replayed_passive_odom')
        if all(k in self.gids for k in ('pub:/joint_states','pub:/clock')):
            require(row.get('joint_gid') == self.gids['pub:/joint_states'] and
                    row.get('clock_gid') == self.gids['pub:/clock'], 'wrong_passive_odom_source')
        self.passive_health.append((row,received))
        self.passive_same_transform(row)

    def passive_tf_event(self, msg):
        received = monotonic_ns()
        for tf in msg.transforms:
            parent, child = tf.header.frame_id, tf.child_frame_id
            if (parent,child) == ('map','odom'):
                self.passive_map_tf = True
                continue
            if parent != 'odom' and child not in ('odom','base_footprint'):
                continue
            require((parent,child) == ('odom','base_footprint') and len(msg.transforms) == 1,
                    'competing_passive_odom_edge')
            p,q = tf.transform.translation,tf.transform.rotation
            require(all(map(isfinite,(p.x,p.y,p.z,q.x,q.y,q.z,q.w))) and
                    abs(p.z)+abs(q.x)+abs(q.y) < 1e-9 and abs(hypot(q.z,q.w)-1.) < 1e-9,
                    'invalid_passive_odom_transform')
            stamp = ns(tf.header.stamp)
            require(stamp > 0 and (not self.passive_tf or stamp > self.passive_tf[-1][0]),
                    'competing_or_reordered_odom_transform')
            xy_yaw = (p.x,p.y,atan2(2*q.w*q.z,1-2*q.z*q.z))
            self.passive_tf.append((stamp,received,xy_yaw))
            for row,_ in reversed(self.passive_health):
                if row['stamp_ns'] == stamp:
                    self.passive_same_transform(row)
                    break

    def passive_same_transform(self,row):
        for tf in reversed(self.passive_tf):
            if tf[0] == row['stamp_ns']:
                pose = row['odom_xyyaw']
                require(dist(tf[2][:2],pose[:2]) < 1e-9 and abs(wrap(tf[2][2]-pose[2])) < 1e-9,
                        'conflicting_passive_odom_transform')
                return tf
        return None

    def passive_graph(self, require_amcl):
        # Jazzy diff_drive_controller advertises a dormant /tf even with
        # enable_odom_tf=false. Match real edge data, not topic exclusivity.
        allowed = {PASSIVE_OWNER,'robot_state_publisher','base_controller','amcl'}
        found = {}
        for row in self.get_publishers_info_by_topic('/tf'):
            owner = row.node_name
            if owner == '_NODE_NAME_UNKNOWN_':
                return False
            gid = bytes(row.endpoint_gid).hex()
            require(row.node_namespace == '/' and row.topic_type == 'tf2_msgs/msg/TFMessage'
                    and gid and int(gid,16)>0 and owner in allowed and owner not in found,
                    'competing_passive_tf_owner')
            require(self.passive_tf_gids.get(owner,gid) == gid, 'replaced_passive_tf_owner')
            found[owner] = gid
        for owner,gid in found.items():
            if owner not in self.passive_tf_gids:
                self.record('passive_tf_endpoint', owner=owner, gid=gid)
        self.passive_tf_gids.update(found)
        required = {PASSIVE_OWNER,'robot_state_publisher'}
        if require_amcl:
            required.add('amcl')
        return (required.issubset(found) and self.passive_tf_gids.keys() <= found.keys()
                and (not require_amcl or self.passive_map_tf))

    def passive_wall_deadline(self,evidence):
        row,received,tf,wheel = evidence
        return min(self.clock_rx,row['joint_rx_ns'],row['clock_rx_ns'],row['issued_ns'],
                   row['graph_checked_ns'],received,tf[1],wheel[1])+120*MS

    def passive_fresh(self,evidence,now):
        row,received,tf,wheel = evidence
        return (fresh(self.sim,row['stamp_ns'],120) and fresh(self.sim,row['clock_ns'],120)
                and max(self.clock_rx,row['joint_rx_ns'],row['clock_rx_ns'],row['issued_ns'],
                        row['graph_checked_ns'],received,tf[1],wheel[1]) <= now
                and now < self.passive_wall_deadline(evidence))

    def passive_poll_interval(self):
        self.passive_monitor()
        evidence = self.passive_motion
        if evidence is None:
            return .01
        # A silent passive TF process cannot leave old controller output
        # active until the independent 200ms navigation watchdog.
        return min(.01,max(0.,(self.passive_wall_deadline(evidence)-monotonic_ns())*1e-9))

    def passive_monitor(self):
        evidence = self.passive_motion
        if evidence is None:
            return
        now = monotonic_ns()
        later = None
        if self.passive_fresh(evidence,now):
            later = self.passive_match(only_newest=True,after_sequence=evidence[0]['sequence'])
            now = monotonic_ns()
        if not self.passive_fresh(evidence,now):
            self.passive_veto = True
            self.write()
            self.record('passive_odom_motion_expired', **self.passive_evidence(evidence),
                        detected_rx_ns=now, zero_command_rx_ns=self.last_write)
            raise ValueError('passive_odom_motion_expired')
        if later is not None and self.passive_fresh(later,now):
            # Liveness only: no refresh of command, P11, or actual stop.
            self.passive_motion = later
            self.record('passive_odom_liveness', **self.passive_evidence(later),
                        previous_sequence=evidence[0]['sequence'], checked_rx_ns=now,
                        active_command_rx_ns=self.last_write)

    @staticmethod
    def passive_evidence(evidence):
        row,received,tf,wheel = evidence
        return dict(stamp=row['stamp_ns'], sequence=row['sequence'], health_issued_ns=row['issued_ns'],
                    health_rx_ns=received, source_joint_rx_ns=row['joint_rx_ns'],
                    source_graph_rx_ns=row['graph_checked_ns'], source_clock_ns=row['clock_ns'],
                    source_clock_rx_ns=row['clock_rx_ns'], tf_rx_ns=tf[1], wheel_rx_ns=wheel[1],
                    joint_gid=row['joint_gid'], clock_gid=row['clock_gid'],
                    odom_xyyaw=tf[2], wheel_positions=wheel[2])

    def passive_current(self, *, require_amcl):
        require(self.passive_suppressed, 'stock_odom_tf_not_disabled')
        require(self.children['passive_odom'].poll() is None, 'passive_odom_exited')
        if not (self.endpoint(PASSIVE_HEALTH,PASSIVE_OWNER,'std_msgs/msg/String') and
                self.endpoint('/joint_states','joint_state_broadcaster','sensor_msgs/msg/JointState') and
                self.endpoint('/clock','ros_gz_bridge','rosgraph_msgs/msg/Clock') and
                self.endpoint('/base_controller/odom','base_controller','nav_msgs/msg/Odometry') and
                self.passive_graph(require_amcl)):
            return None
        return self.passive_match()

    def passive_match(self, *, only_newest=False, after_sequence=0, exact_stamp=None):
        for row,received in reversed(self.passive_health):
            if exact_stamp is not None and row['stamp_ns'] != exact_stamp:
                continue
            if row['sequence'] <= after_sequence:
                break
            if row['stamp_ns'] > self.sim or row['clock_ns'] > self.sim:
                continue  # wait for the original local clock; never re-stamp
            require(row.get('joint_gid') == self.gids['pub:/joint_states'] and
                    row.get('clock_gid') == self.gids['pub:/clock'], 'wrong_passive_odom_source')
            tf = self.passive_same_transform(row)
            wheel = next((item for item in reversed(self.local_wheel_angles)
                          if item[0] == row['stamp_ns']), None)
            if wheel is not None:
                require(tuple(row['wheel_positions']) == wheel[2], 'conflicting_passive_odom_wheels')
            if tf is not None and wheel is not None:
                evidence = row,received,tf,wheel
                return evidence if self.passive_fresh(evidence,monotonic_ns()) else None
            if only_newest:
                break
        return None

    def start_passive_odom(self, deadline):
        from rcl_interfaces.msg import ParameterType
        from rcl_interfaces.srv import GetParameters

        client = self.create_client(GetParameters,'/base_controller/get_parameters')
        try:
            def controller_ready():
                return (self.get_node_names_and_namespaces().count(('base_controller','/')) == 1 and
                        client.service_is_ready() and dict(self.get_service_names_and_types_by_node(
                            'base_controller','/')).get('/base_controller/get_parameters') ==
                            ['rcl_interfaces/srv/GetParameters'])
            self.wait_for(controller_ready,deadline-monotonic(),'no_stock_odom_parameter_service')
            request = GetParameters.Request(names=['enable_odom_tf'])
            response = client.call_async(request)
            self.wait_for(response.done,deadline-monotonic(),'no_stock_odom_parameter_receipt')
            readback = response.result()
            require(readback is not None and len(readback.values)==1 and
                    readback.values[0].type == ParameterType.PARAMETER_BOOL and
                    not readback.values[0].bool_value, 'stock_odom_tf_not_disabled')
            self.passive_suppressed = True
            self.record('passive_odom_stock_readback', enable_odom_tf=False, spawn=AUTHORED_SPAWN)
        finally:
            self.destroy_client(client)
        env = dict(os.environ,M1_PASSIVE_ODOM_KEY=self.passive_key.hex())
        self.start('passive_odom',sys.executable,'-B',str(ROOT/'tools/m1_passive_odom_ros.py'),
                   '--run-id',self.passive_run,'--spawn',*(str(x) for x in AUTHORED_SPAWN),env=env)

        def ready():
            evidence = self.passive_current(require_amcl=False)
            if evidence is None:
                return False
            now = monotonic_ns()
            stock = self.passive_stock_odom
            if stock is None or not fresh(self.sim,stock[0],120) or not fresh(now,stock[1],120):
                return False
            d, _, _ = self.recent('joint',now)
            require(max(map(abs,d)) <= .12 and self.recent('output',now)==(0.,0.)
                    and hypot(*evidence[2][2][:2]) <= .002 and abs(evidence[2][2][2]) <= .005
                    and hypot(*stock[2:4]) <= .002 and abs(stock[4]) <= .005
                    and abs(stock[5]) <= .002 and abs(stock[6]) <= .010,
                    'passive_odom_not_held_at_boot')
            self.record('passive_odom_ready', **self.passive_evidence(evidence), raw_stock_odom=stock)
            self.summary['passive_odom_ready'] = True
            return True

        self.wait_for(ready,min(10.,deadline-monotonic()),'passive_odom_start_timeout')
        self.destroy_subscription(self.passive_stock_sub)

    def check_rack_wall_profile(self, map_file, deadline):
        from rcl_interfaces.msg import ParameterType
        from rcl_interfaces.srv import GetParameters

        wanted = (('map_server','yaml_filename',ParameterType.PARAMETER_STRING,str(map_file)),
                  ('lidar_localization','native_wall_angles',ParameterType.PARAMETER_BOOL,True))
        clients = [self.create_client(GetParameters,'/'+node+'/get_parameters')
                   for node,_,_,_ in wanted]
        try:
            def registered():
                names = self.get_node_names_and_namespaces()
                return all(names.count((node,'/')) == 1 and client.service_is_ready() and
                           dict(self.get_service_names_and_types_by_node(node,'/')).get(
                               '/'+node+'/get_parameters') == ['rcl_interfaces/srv/GetParameters']
                           for (node,_,_,_),client in zip(wanted,clients))

            self.wait_for(registered,deadline-monotonic(),'no_rack_wall_profile_servers')
            require(registered() and monotonic() < deadline,'rack_wall_profile_servers_lost')
            replies = [client.call_async(GetParameters.Request(names=[key]))
                       for (_,key,_,_),client in zip(wanted,clients)]
            self.wait_for(lambda:all(reply.done() for reply in replies),deadline-monotonic(),
                          'rack_wall_profile_readback_timeout')
            for (_,_,typ,expected),reply in zip(wanted,replies):
                result = reply.result()
                require(result is not None and len(result.values) == 1 and
                        result.values[0].type == typ, 'rack_wall_profile_bad_parameter')
                val = result.values[0]
                actual = val.string_value if typ == ParameterType.PARAMETER_STRING else val.bool_value
                require(actual == expected, 'rack_wall_profile_mismatch')
            require(registered() and monotonic() < deadline, 'rack_wall_profile_servers_lost')
            self.record('rack_wall_profile_readback', native_wall_angles=True,
                        wall_topic='/training/lidar/walls',
                        map_yaml=map_file.name, map_resolution_m=.005,
                        map_yaml_sha256=self.rack_wall_hashes[0], map_pgm_sha256=self.rack_wall_hashes[1])
        finally:
            for client in clients:
                self.destroy_client(client)

    def read_passive_amcl_model(self, deadline):
        from rcl_interfaces.msg import ParameterType
        from rcl_interfaces.srv import GetParameters

        topic = '/amcl/get_parameters'
        client = self.create_client(GetParameters,topic)
        try:
            def registered():
                return (self.get_node_names_and_namespaces().count(('amcl','/')) == 1 and
                        dict(self.get_service_names_and_types_by_node('amcl','/')).get(topic) ==
                        ['rcl_interfaces/srv/GetParameters'] and client.service_is_ready())

            self.wait_for(registered,deadline-monotonic(),'no_passive_amcl_parameter_service')
            require(registered() and monotonic() < deadline, 'passive_amcl_parameter_service_lost')
            keys = ['robot_model_type','scan_topic'] if self.front_rack else ['robot_model_type']
            string_count = len(keys)
            if self.local_mode in ('dock', 'pick', 'deliver', 'deliver_all'):
                keys.extend(f'alpha{i}' for i in range(1,6))
            response = client.call_async(GetParameters.Request(names=keys))
            self.wait_for(response.done,deadline-monotonic(),'no_passive_amcl_parameter_receipt')
            readback = response.result()
            require(readback is not None and len(readback.values) == len(keys) and
                    all(val.type == ParameterType.PARAMETER_STRING for val in readback.values[:string_count]) and
                    readback.values[0].string_value == AMCL_OMNI and registered() and
                    monotonic() < deadline, 'wrong_passive_amcl_motion_model')
            extra = {}
            if self.front_rack:
                require(readback.values[1].string_value == '/training/lidar/walls',
                        'wrong_passive_amcl_wall_source')
                extra['scan_topic'] = readback.values[1].string_value
            for key, val in zip(keys[string_count:], readback.values[string_count:], strict=True):
                require(val.type == ParameterType.PARAMETER_DOUBLE and val.double_value == .01,
                        'wrong_passive_pivot_noise')
                extra[key] = val.double_value
            self.record('passive_amcl_model_readback', node='amcl', robot_model_type=AMCL_OMNI, **extra)
            self.summary['passive_amcl_omni'] = True
        finally:
            self.destroy_client(client)

    def start_localization(self, run, deadline):
        from lifecycle_msgs.msg import State
        from lifecycle_msgs.srv import GetState
        from nav2_msgs.srv import ManageLifecycleNodes
        from std_srvs.srv import Trigger

        require(not self.active and self.zero is None, 'nav2_after_motion_authority')
        require('localization' not in self.children, 'nav2_startup_already_attempted')
        map_file = run/('localization_true_walls.yaml' if self.front_rack else 'localization.yaml')
        self.start('localization', 'ros2', 'launch', 'training_localization', 'localization.launch.py',
                   'map:=' + str(map_file), 'trajectory:=' + str(self.out / 'poses.csv'),
                   'input_trace:=' + str(self.out / 'p11-inputs.csv'), 'autostart:=false',
                   *(('amcl_motion_model:=omni',) if self.passive_amcl_omni else ()),
                   *(('passive_pivot:=true',) if self.local_mode in ('dock', 'pick', 'deliver', 'deliver_all') else ()),
                   *(('native_wall_angles:=true',) if self.front_rack else ()))
        nodes = ('map_server', 'amcl')
        manager = 'localization_manager'
        manage_srv = '/' + manager + '/manage_nodes'
        active_srv = '/' + manager + '/is_active'
        states = {name: self.create_client(GetState, '/' + name + '/get_state')
                  for name in nodes}
        active = self.create_client(Trigger, active_srv)
        manage = self.create_client(ManageLifecycleNodes, manage_srv)
        clients = (*states.values(), active, manage)
        expected = {name: {'/' + name + '/get_state': ['lifecycle_msgs/srv/GetState'],
                           '/' + name + '/change_state': ['lifecycle_msgs/srv/ChangeState']}
                    for name in nodes}
        expected[manager] = {active_srv: ['std_srvs/srv/Trigger'],
                             manage_srv: ['nav2_msgs/srv/ManageLifecycleNodes']}

        def registered():
            names = self.get_node_names_and_namespaces()
            for owner, wanted in expected.items():
                count = names.count((owner, '/'))
                require(count <= 1, 'competing_lifecycle_node:' + owner)
                if count != 1:
                    return False
                found = dict(self.get_service_names_and_types_by_node(owner, '/'))
                if any(found.get(topic) != typ for topic, typ in wanted.items()):
                    return False
            if self.local_opt:
                own = dict(self.get_client_names_and_types_by_node(manager, '/'))
                if any(own.get(topic) != typ for name in nodes for topic, typ in expected[name].items()):
                    return False
            return all(client.service_is_ready() for client in clients)

        graph_since = graph_last = None

        def settled():
            nonlocal graph_since, graph_last
            now = monotonic_ns()
            if graph_last is not None and now - graph_last < 20*MS:
                return False
            visible = registered()
            observed = monotonic_ns()
            if not visible or observed - now > 100*MS:
                graph_since = graph_last = None
                return False
            if graph_last is None or observed - graph_last > 100*MS:
                graph_since = observed
            graph_last = observed
            return graph_last - graph_since >= 500*MS

        def bounded_wait(ready, failure):
            self.wait_for(ready, deadline - monotonic(), failure)
            require(monotonic() < deadline, failure)

        def state_receipts(stage):
            # Jazzy advertises the manager services before it spins their
            # callback group. A real is_active reply also proves it is spinning.
            futures = {name: client.call_async(GetState.Request()) for name, client in states.items()}
            status = active.call_async(Trigger.Request())
            bounded_wait(lambda: status.done() and all(f.done() for f in futures.values()),
                         'nav2_' + stage + '_response_timeout')
            replies = {name: f.result() for name, f in futures.items()}
            activity = status.result()
            require(activity is not None and all(r is not None for r in replies.values()),
                    'nav2_' + stage + '_missing_response')
            return {name: r.current_state.id for name, r in replies.items()}, activity.success

        try:
            if self.local_opt:
                # Graph settling is a discovery mitigation only; it does not
                # prove the manager's replies or permit any state transition.
                bounded_wait(settled, 'nav2_lifecycle_graph_not_stable')
                self.record('nav2_lifecycle_graph_settled', manager=manager,
                            stable_ms=(graph_last-graph_since)//MS)
            else:
                bounded_wait(registered, 'nav2_lifecycle_services_timeout')
            before, was_active = state_receipts('unconfigured')
            self.record('nav2_lifecycle_preflight', states=before, manager_active=was_active)
            require(not was_active and all(x == State.PRIMARY_STATE_UNCONFIGURED for x in before.values()),
                    'nav2_not_unconfigured')
            require(registered(), 'nav2_lifecycle_services_lost')
            if self.passive_amcl_omni:
                self.read_passive_amcl_model(deadline)
            if self.front_rack:
                self.check_rack_wall_profile(map_file,deadline)

            # Exactly one tracked stock activation. A failed/ambiguous reply
            # may have changed a node; do not retry the transition or reset.
            request = ManageLifecycleNodes.Request()
            request.command = ManageLifecycleNodes.Request.STARTUP
            if self.passive_odom:
                evidence = self.passive_current(require_amcl=False)
                require(evidence is not None and self.passive_fresh(evidence,monotonic_ns()),
                        'passive_odom_unready_before_nav2')
                self.record('passive_odom_nav2_startup', **self.passive_evidence(evidence))
            self.record('nav2_startup_request')
            require(monotonic() < deadline, 'nav2_startup_response_timeout')
            future = manage.call_async(request)
            bounded_wait(future.done, 'nav2_startup_response_timeout')
            response = future.result()
            require(response is not None and response.success, 'nav2_startup_rejected')

            after, is_active = state_receipts('active')
            self.record('nav2_lifecycle_result', states=after, manager_active=is_active)
            require(is_active and all(x == State.PRIMARY_STATE_ACTIVE for x in after.values()),
                    'nav2_not_active')
        finally:
            for client in clients:
                self.destroy_client(client)

    def activate_rack_controllers(self, names, deadline):
        # With Gazebo running but the command producer still inactive, qualify the
        # real bridge clock after manager discovery. Never filter cmd_vel_out.
        from controller_manager_msgs.srv import ListControllers, SwitchController

        def wait(pred, label):
            self.wait_for(pred, deadline-monotonic(), label)
            require(monotonic()<deadline, label)
        listing=self.create_client(ListControllers,'/controller_manager/list_controllers')
        switch=self.create_client(SwitchController,'/controller_manager/switch_controller')
        try:
            wait(lambda: listing.service_is_ready() and switch.service_is_ready(),'rack_controller_services')
            def states(state):
                fut=listing.call_async(ListControllers.Request())
                wait(fut.done,'rack_controller_state_timeout')
                reply=fut.result()
                require(reply is not None and len(reply.controller)==len(names) and
                        {v.name:v.state for v in reply.controller}=={n:state for n in names},
                        'rack_controller_states_'+state)
            states('inactive')
            first=prev=None; count=0
            def settled():
                nonlocal first,prev,count
                if not self.endpoint('/clock','ros_gz_bridge','rosgraph_msgs/msg/Clock'):
                    return False
                peers=[r for r in self.get_subscriptions_info_by_topic('/clock')
                       if (r.node_name,r.node_namespace)==('controller_manager','/')]
                require(len(peers)<=1,'ambiguous_manager_clock')
                if not peers or not self.endpoint(CMD+'_out','base_controller','geometry_msgs/msg/TwistStamped'):
                    first=prev=None;count=0;return False
                peer=peers[0]
                require(peer.topic_type=='rosgraph_msgs/msg/Clock','wrong_manager_clock_type')
                gid=bytes(peer.endpoint_gid).hex()
                require(gid and int(gid,16)>0,'missing_manager_clock_identity')
                stamp,rx=self.sim,self.clock_rx
                if not (stamp>0 and rx>0 and 0<=monotonic_ns()-rx<40*MS):
                    first=prev=None;count=0;return False
                if prev:
                    require(gid==prev[2],'replaced_manager_clock')
                    if stamp==prev[0]:return False
                    if not (0<stamp-prev[0]<=40*MS and 0<rx-prev[1]<=40*MS):
                        first=prev=None;count=0
                prev=(stamp,rx,gid)
                if first is None:first=prev
                count+=1
                return count>=30 and stamp-first[0]>=300*MS and rx-first[1]>=300*MS
            wait(settled,'rack_clock_not_stable_before_activation')
            require(not self.active and not self.last_write and not self.zero and not self.telemetry['output'],
                    'unexpected_preactivation_command_or_output')
            self.record('rack_clock_before_activation',first_sim_ns=first[0],last_sim_ns=prev[0],
                        first_rx_ns=first[1],last_rx_ns=prev[1],distinct_samples=count,
                        manager_clock_gid=prev[2],clock_gid=self.gids['pub:/clock'],
                        output_gid=self.gids['pub:'+CMD+'_out'])
            request=SwitchController.Request()
            request.activate_controllers=list(names);request.strictness=SwitchController.Request.STRICT
            request.activate_asap=False;request.timeout.sec=15
            fut=switch.call_async(request)
            wait(fut.done,'rack_controller_activation_timeout')
            require(fut.result() is not None and fut.result().ok,'rack_controller_activation_failed')
            states('active')
        finally:
            self.destroy_client(listing);self.destroy_client(switch)

    def boot(self):
        run = self.out / 'field'
        if self.front_rack:
            from training_sim.field import write_amcl_wall_map

            run.mkdir(mode=0o700)
            metadata = write_amcl_wall_map(config(),run)
            self.rack_wall_hashes = tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                          (metadata,metadata.with_suffix('.pgm')))
        warm = None
        if self.local_mode in ('rack', 'search', 'dock', 'pick', 'deliver', 'deliver_all'):
            warm = self.out/'renderer.ready'
            self.start('renderer', sys.executable, '-B',
                          str(ROOT/'tools/m1_warm_camera.py'))
        seed = os.getenv('M1_SEED', '7')
        bar_gap = os.getenv('M1_BAR_GAP', '1.0')
        self.summary.update(seed=int(seed), bar_gap=float(bar_gap))
        self.start('gazebo', 'ros2', 'launch', 'training_bringup', 'sim.launch.py',
                   'robot_xacro:=' + str(stock_profile(self.out, light_rgbd=self.local_opt,
                                                       passive_odom=self.passive_odom)),
                   'run_directory:=' + str(run),
                   'gui:=false', 'sensors:=true', 'bridge_camera:=false',
                   *(('split_lidar:=true',) if self.local_mode else ()),
                   'spawn:=start', 'seed:=' + seed, 'bar_gap:=' + bar_gap)
        self.wait_for(lambda: self.sim > 0 and (run / 'localization.yaml').is_file(),
                      60, 'sim_start_timeout')
        if warm is not None:
            self.wait_for(warm.is_file, 60., 'renderer_not_ready')
            self.record('renderer_warmed')
        names=('joint_state_broadcaster','base_controller','arm_controller')
        controller_deadline=monotonic()+100
        spawner = launch(self.stack, self.out, 'controllers', 'ros2', 'run', 'controller_manager',
                         'spawner', *names, '--controller-manager', '/controller_manager',
                         '--inactive' if self.front_rack else '--activate-as-group',
                         '--controller-manager-timeout', '60', '--switch-timeout', '15',
                         '--service-call-timeout', '20')
        self.wait_for(lambda: spawner.poll() is not None, controller_deadline-monotonic(), 'controller_timeout')
        require(spawner.returncode == 0, 'controller_activation')
        if self.front_rack:
            self.activate_rack_controllers(names,controller_deadline)
        localization_deadline = monotonic() + 60
        if self.passive_odom:
            self.start_passive_odom(localization_deadline)
        self.start_localization(run, localization_deadline)
        self.wait_for(lambda: self.sealed is False and self.pair and self.exclusive() and
                      all(len(samples) >= 2 for samples in self.telemetry.values()),
                      localization_deadline - monotonic(), 'missing_localization_or_feedback')
        pre_stow_stop = self.stop()
        # Reuse the existing empty-arm stow only. Never call it under load.
        stow = launch(self.stack, self.out, 'stow', 'ros2', 'run', 'training_control', 'pickup',
                      '--ros-args', '-p', 'mode:=stow', '-p', 'use_sim_time:=true')
        self.stow_stop = pre_stow_stop
        try:
            self.wait_for(lambda: stow.poll() is not None, 30, 'stow_timeout')
        finally:
            self.stow_stop = None
        require(stow.returncode == 0, 'stow_failed')
        completed = self.sim
        self.wait_for(lambda: self.pair and self.valid_rx and
                      self.telemetry['joint'][-1][0] > completed and
                      stowed(*self.telemetry['joint'][-1][2][1:]), 3, 'stow_not_settled')
        self.guard()
        self.active = True
        if self.local_mode in ('rack', 'search', 'dock', 'pick', 'deliver', 'deliver_all'):
            self.wall_tracking = True
        self.stop()

    def begin_stop(self):
        self.feedback_strict = True
        self.still = []
        self.write()
        self.zero = dict(command_ns=self.sim, command_rx_ns=self.last_write, limited_ns=0)

    def stop(self, *, timeout=5, renewing=False, extra_guard=None):
        if not renewing:
            self.begin_stop()
        # This exception to immediate abort is scoped to the already-revoked
        # first-rack wall recovery. Ordinary travel/loaded stops keep guard().
        clock_wait = (WallClockStopRecovery(self, deadline_ns=monotonic_ns()+int(timeout*1e9))
                      if renewing and extra_guard is None and self.front_rack
                      and self.wall_tracking and self.wall_interruption is not None
                      and self.transport is None and self.arm_task is None else None)

        def stopped():
            if clock_wait is not None and (not clock_wait.ready or
                                            not fresh(monotonic_ns(), self.clock_rx, 120)):
                return False
            if extra_guard is not None:
                extra_guard()
            if monotonic_ns() - self.last_write >= 50*MS:
                self.write()
            return (len(self.still) >= 3 and self.still[-1] - self.still[0] >= 120*MS
                    and self.sim >= self.still[-1] and (renewing or
                         (self.pair and self.pair[0] > self.zero['limited_ns'])))

        self.wait_for(stopped, timeout, 'zero_not_confirmed', require_pair=not renewing,
                      camera_monitor=clock_wait.check if clock_wait is not None else None)
        return self.record_stop()

    def record_stop(self):
        proof = dict(self.zero, first_still_ns=self.still[0], confirmed_ns=self.still[-1],
                     confirmed_rx_ns=self.telemetry['joint'][-1][1], samples=len(self.still))
        self.record('stopped', **proof)
        return proof

    def reacquire(self, route, deadline, clearance_floor=RESERVE, *, rack_regression=False):
        # Only this already-zero hold can wait past an expired pose/scan.
        # Wheel, clock, ownership, arm, seal and invalid/obstacle checks remain.
        proof = self.stop(timeout=deadline-monotonic(), renewing=True)

        def ready():
            now = monotonic_ns()
            if now - self.last_write >= 50*MS:
                self.write()
            require(self.still and self.still[0] == proof['first_still_ns'],
                    'recovery_stop_lost')
            stamp, rx, _ = self.pair
            return (self.pending is None and stamp > proof['confirmed_ns'] and
                    rx > proof['confirmed_rx_ns'] and
                    fresh(self.sim, stamp, 250) and fresh(now, rx, 250))

        self.wait_for(ready, deadline-monotonic(), 'no_fresh_pair_after_recovery_stop',
                      require_pair=False)
        stamp, pose, rates = self.guard()
        require(max(map(abs, rates)) <= .12, 'recovery_stop_lost')
        if rack_regression:
            # After independent zero and a new original P11/scan, the same
            # progress frontier must be reached; never rebase to the retreat.
            route.command(pose, rack_resume=True)
            clearance_floor = max(clearance_floor, RACK_TAIL_RESERVE)
        else:
            route.command(pose)
        tail = (pose[:2], *route.path[route.index+1:])
        clearance = swept_clearance(self.grid, tail)
        if self.rack_search and max(pose[0], route.path[route.index][0]) >= RACK_APERTURE_X:
            clearance_floor = max(clearance_floor, RACK_TAIL_RESERVE)
        require(clearance > clearance_floor, 'recovery_corridor')
        self.guard()
        self.record('nav_reacquired', stamp=stamp, pair_rx_ns=self.pair[1], pose=pose,
                    segment=route.index, static_min_m=clearance, stop=proof)
        if rack_regression:
            self.record('rack_progress_reacquired', stamp=stamp, pair_rx_ns=self.pair[1], pose=pose,
                        peak_m=route.rack_peak, segment=route.index, stop=proof)
        return stamp

    def navigate(self):
        stamp, pose, _ = self.guard()
        route = Route.plan(self.grid, pose[:2])
        self.record('route', stamp=stamp, start=route.start, goal=VIEW, grid=route.grid_points,
                    executed=route.path, static_min_m=route.static_min, vmax=MAX_SPEED, wmax=MAX_TURN)
        proof, stamp, p, _ = self.follow_stock_route(route, stamp)
        self.summary.update(navigation=True, view_pose=p, view_stamp=stamp, stop=proof,
                            clearance_static_m=route.static_min)
        self.record('view_reached', **self.summary)
        print('M1 NAV_STOP', json.dumps(self.summary), flush=True)

    def follow_stock_route(self, route, stamp, deadline=None, *, predock=False, retried=False,
                           rack_floor=None, front_guide=None):
        front_apron = isinstance(route,ApronFrontRoute)
        require(front_guide is None or (self.front_rack and self.passive_odom and
                front_guide.center is route and not predock and not retried and rack_floor is None),
                'front_rack_unbound_route')
        clearance_floor = RESERVE + PREDOCK_CUSHION if predock else (
            rack_floor if rack_floor is not None else RESERVE)
        require(route.static_min > clearance_floor, 'insufficient_corridor')
        self.zero = None
        self.write()
        last = stamp
        speed = turn = 0.
        deadline = monotonic()+240 if deadline is None else deadline
        terminal_deadline = None
        waiting = budget_stop = rack_regression = False

        def expired():
            nonlocal waiting
            if monotonic_ns() - self.last_write < 200*MS:
                return False
            expired_at = self.last_write
            self.begin_stop()
            self.record('nav_renewal_lost', last_pair_ns=last, last_command_rx_ns=expired_at,
                        zero=dict(self.zero), already_retried=retried)
            require(not front_apron, 'apron_front_no_renewal')
            require(front_guide is None, 'front_rack_no_renewal')
            require(not retried, 'nav_renewal_timeout')
            waiting = True
            return True

        def tracking():
            nonlocal last, speed, turn, terminal_deadline, budget_stop, waiting, rack_regression
            current, p, _ = self.guard()
            if (front_guide and self.wall_tracking and self.passive_motion is not None
                    and current == last and self.wall_interruption is None
                    and monotonic_ns()-self.last_write >= 150*MS):
                # A delayed cloud must never extend the last motion command.
                # Revoke early, then require a new stop and recheck the path.
                self.begin_stop()
                self.wall_interruption = current
                self.record('wall_withdrawal', stamp=current, zero=dict(self.zero),
                            reason='fix_renewal_late')
            if self.wall_interruption is not None:
                require(front_guide and self.zero and not self.passive_motion,
                        'unbound_wall_interruption')
                waiting = True
                return True
            if predock:
                require(monotonic() < deadline, 'predock_deadline_before_command')
                require(self.local_fixes[current][3] > LOCAL_LIDAR_MIN, 'predock_live_obstacle')
            # A late new arrival cannot renew an already expired command.
            if expired():
                return True
            if self.pending is not None or current == last:
                return False
            require(0 < current-last < (120 if self.wall_tracking else 250)*MS, 'route_renewal_gap')
            try:
                if front_guide is None:
                    v, w, done = route.command(p)
                    advice = None
                else:
                    advice = front_guide.advice(p,speed)
                    v, w, done = advice.v_ceiling_m_s, advice.w_request_rad_s, advice.arrived
            except RackAlongRegression as fault:
                self.begin_stop()
                self.record('rack_progress_regression', stamp=current, pair_rx_ns=self.pair[1], pose=p,
                            segment=route.index, peak_m=fault.peak, along_m=fault.along,
                            zero=dict(self.zero), already_retried=retried)
                require(front_guide is None, 'front_rack_no_rebind_after_regression')
                require(not retried, 'rack_along_regression_repeated')
                waiting = rack_regression = True
                return True
            if route.finalizing:
                if terminal_deadline is None:
                    terminal_deadline = monotonic_ns() + 4_000*MS
                    self.record('terminal_heading_latched', stamp=current, pose=p)
                require(monotonic_ns() < terminal_deadline, 'terminal_heading_timeout')
            if done:
                return True
            dt = min(.1, (current-last)*1e-9)
            cap = route.linear_cap(p) if rack_floor is not None else None
            if cap is not None:
                v = min(v, cap)
            speed = 0. if route.finalizing else speed + clip(v-speed, .24*dt)
            if cap is not None:
                speed = min(speed, cap)
            turn += clip(w-turn, 1.6*dt)
            if front_apron:
                speed, turn = route.cap_front_twist(p,speed,turn)
            if advice is not None:
                speed, turn = front_guide.cap_twist(advice,speed,turn)
            require(self.exclusive(), 'driver_conflict')
            self.guard()
            if predock:
                require(monotonic() < deadline, 'predock_deadline_before_command')
            if expired():
                return True
            if predock:
                if not self.predock_scan_current(current):
                    return False
                if max(self.predock_account(require_current=True)) >= PREDOCK_MAX_PATH-PREDOCK_BRAKE_RESERVE:
                    self.write()
                    budget_stop = True
                    return True
                require(monotonic() < deadline, 'predock_deadline_before_command')
            if self.passive_odom:
                cutoff = min(int(deadline*1e9),self.last_write+200*MS,
                             terminal_deadline or sys.maxsize)
                self.write(speed,turn,passive_deadline=cutoff)
            else:
                self.write(speed,turn)
            if advice is not None and (speed or turn):
                self.record('rack_front_command', stamp=current, front_segment=advice.front_segment,
                            center_segment=advice.true_center_segment, speed_cap_m_s=advice.v_ceiling_m_s,
                            v=speed, w=turn, command_rx_ns=self.last_write)
            last = current
            return False

        while True:
            self.wait_for(tracking, deadline-monotonic(), 'navigation_timeout')
            if not waiting:
                break
            retried, waiting = True, False
            recovery_deadline = min(deadline, monotonic()+2.)
            if rack_regression:
                last = self.reacquire(route, recovery_deadline, clearance_floor, rack_regression=True)
                require(monotonic() < recovery_deadline, 'rack_regression_recovery_timeout')
                rack_regression = False
            else:
                last = self.reacquire(route, recovery_deadline, clearance_floor)
            if self.wall_interruption is not None:
                require(last > self.wall_interruption and self.rack_probe.current(last, monotonic_ns())
                        and monotonic() < recovery_deadline, 'wall_recovery_unqualified')
                front_guide.advice(self.pair[2], 0.)
                self.record('wall_reacquired', lost=self.wall_interruption, stamp=last)
                self.wall_interruption = None
            if predock:
                require(self.local_fixes[last][3] > LOCAL_LIDAR_MIN, 'predock_live_obstacle')
            self.zero = None
            speed = turn = 0.
            self.write()
        proof = self.stop(timeout=min(5., deadline-monotonic())) if predock else self.stop()
        self.wait_for(lambda: (self.pair[0] > proof['confirmed_ns'] and
                              (not predock or (self.pair[1] > proof['confirmed_rx_ns']
                                               and self.predock_scan_current(self.pair[0])))),
                      min(1., deadline-monotonic()) if predock else 1., 'no_post_stop_fix')
        stamp, p, rates = self.guard()
        if budget_stop:
            self.record('predock_distance_reserve_stop', stop=proof, **self.predock_travel_evidence())
            raise ValueError('predock_distance_reserve')
        require(route.at_view(p) and max(map(abs, rates)) <= .12, 'not_at_view')
        if predock:
            require(monotonic() < deadline and self.local_fixes[stamp][3] > LOCAL_LIDAR_MIN,
                    'predock_unqualified_stop')
        return proof, stamp, p, retried

    def local_velocity_check(self, v, w):
        if self.local_phase == 'yaw':
            require(abs(v) < 1e-8 and abs(w) <= LOCAL_TURN and w*self.local_turn_sign >= -1e-8,
                    'outside_local_yaw_authority')
        elif self.local_phase == 'forward':
            require(0 <= v <= LOCAL_SPEED and abs(w) < 1e-8, 'outside_local_forward_authority')

    def local_optical_unique(self, row):
        if row['target_state'] != Target.VALID:
            return False
        if self.multi_bay and row['effective_same_class_count'] >= 1:
            return True
        if row['effective_same_class_count'] != 1:
            return False
        if row['raw_same_class_count'] == 1:
            return 'same_box' not in row
        if 'distinct_far' in row:
            witness = row['distinct_far']
            if (self.docking is None or row['raw_same_class_count'] != 2 or 'same_box' in row
                    or not isinstance(witness, dict) or witness.get('rule') != 'separate_far_depth'
                    or type(row.get('box_yaw_rad')) is not float or abs(row['box_yaw_rad']) > .05):
                return False
            near, far = witness['near'], witness['far']
            x, y, z = row['position_m']
            return (.40 < x < .61 and abs(y) < .012 and abs(z-.20) < .004
                    and isfinite(witness['min_x']) and witness['min_x'] > x+.17
                    and 6 <= near[0] < near[2] <= 474 and 6 <= near[1] < near[3] <= 270
                    and 0 <= far[0] < far[2] <= 480 and 0 <= far[1] < far[3] < near[1]-12)
        same = row.get('same_box')
        patch = (self.docking is not None and isinstance(same, dict)
                 and same.get('rule') == 'shared_top_78'
                 and type(row.get('box_yaw_rad')) is float and abs(row['box_yaw_rad']) <= .05)
        if (row['raw_same_class_count'] != 2 or not isinstance(same, dict) or
                set(same) != {'rule', 'rows'} or (not patch and same['rule'] != 'stock_overlap_depth') or
                not row['rgb_ns'] == row['depth_ns'] == row['calibration_info_ns']):
            return False
        rows = same['rows']
        if not isinstance(rows, list) or len(rows) != 2:
            return False
        for item in rows:
            # Original row index, pixel xyxy, confidence and calibrated XYZ.
            if (not isinstance(item, list) or len(item) != 9 or type(item[0]) is not int or
                    item[0] < 0 or not all(type(v) in (int, float) and isfinite(v) for v in item[1:])):
                return False
            _, x1, y1, x2, y2, conf, x, y, z = item
            if not (6 <= x1 < x2 <= 474 and 6 <= y1 < y2 <= (270 if patch else 264) and self.threshold <= conf <= 1
                    and .4 < x < 1.2 and abs(y) < .35 and .17 < z < .23):
                return False
        a, b = rows
        if (a[0] == b[0] or a[5] != row['confidence'] or a[6:] != row['position_m'] or
                dist(a[6:], b[6:]) > .002):
            return False
        ix = max(0., min(a[3], b[3])-max(a[1], b[1]))
        iy = max(0., min(a[4], b[4])-max(a[2], b[2]))
        intersection = ix * iy
        area = (a[3]-a[1])*(a[4]-a[2]) + (b[3]-b[1])*(b[4]-b[2])
        return intersection / max(area-intersection, 1.) >= .98

    def local_receipt(self, msg):
        require(self.lock_key is not None and len(msg.data) <= 1024, 'bad_local_optical_envelope')
        envelope = json.loads(msg.data)
        require(isinstance(envelope, dict) and set(envelope) == {'payload', 'mac'}
                and isinstance(envelope['payload'], str) and isinstance(envelope['mac'], str)
                and len(envelope['mac']) == 64 and all(c in '0123456789abcdef' for c in envelope['mac']),
                'bad_local_optical_envelope')
        payload = envelope['payload'].encode('utf-8')
        require(hmac.compare_digest(hmac.digest(self.lock_key, payload, 'sha256').hex(), envelope['mac']),
                'unbound_local_optical_publisher')
        row = json.loads(payload)
        require(isinstance(row, dict), 'bad_local_optical_receipt')
        fields = ('rgb_ns', 'depth_ns', 'calibration_info_ns', 'paired_rx_ns')
        require(all(type(row.get(k)) is int and row[k] > 0 for k in fields)
                and row['rgb_ns'] == row['depth_ns'] == row['calibration_info_ns']
                and type(row.get('raw_same_class_count')) is int
                and type(row.get('effective_same_class_count')) is int
                and 0 <= row['effective_same_class_count'] <= row['raw_same_class_count']
                and row.get('target_state') in (Target.VALID, Target.FAULT, Target.NO_TARGET)
                and row.get('target_class') == self.target_class and row.get('target_frame') == 'base_footprint'
                and isinstance(row.get('confidence'), (float, int)) and isfinite(row['confidence'])
                and len(row.get('position_m', ())) == 3 and all(map(isfinite, row['position_m'])),
                'bad_local_optical_receipt')
        stamp = row['rgb_ns']
        if self.rack_search and self.rack_advance is not None:
            self.rack_advance_ingress(
                stamp, self.lock_watermark, 'signed',
                row['target_state'] == Target.NO_TARGET and
                row['raw_same_class_count'] == row['effective_same_class_count'] == 0 and
                row['confidence'] == 0. and tuple(row['position_m']) == (0., 0., 0.)
                and 'same_box' not in row)
        if stamp <= self.lock_watermark:
            if stamp in self.lock_receipts:
                self.lock_receipts[stamp] = None
            self.record('local_optical_receipt_rejected', stamp=stamp, why='repeated_stamp')
            return
        self.lock_watermark = stamp
        self.lock_receipts[stamp] = row, monotonic_ns()
        self.record('local_optical_receipt', receipt=row)
        if self.local_phase is not None and not self.local_optical_unique(row):
            if row['raw_same_class_count'] > 1 and row['target_state'] == Target.VALID:
                if self.docking is not None and self.local_phase == 'forward':
                    if self.zero is None:
                        self.begin_stop()
                    self.docking.interrupted = True
                    self.targets.clear()
                    self.record('dock_ambiguity_brake', stamp=stamp)
                    return
                if not self.local_stop_only:
                    raise LocalOpticalAmbiguity('newest_optical_ambiguity_or_fault')
            else:
                raise ValueError('newest_optical_ambiguity_or_fault')
        if len(self.lock_receipts) > 8:
            del self.lock_receipts[min(self.lock_receipts)]

    @staticmethod
    def local_map_point(pose, point):
        x, y, yaw = pose
        px, py = point[:2]
        return (x+cos(yaw)*px-sin(yaw)*py, y+sin(yaw)*px+cos(yaw)*py)

    def local_target_matches(self, row, stamp, point):
        confidence = self.target_confidence.get(stamp)
        min_conf = .07 if self.docking is not None else self.threshold
        return (row['rgb_ns'] == stamp and row['target_state'] == Target.VALID
                and min_conf <= row['confidence'] <= 1 and confidence is not None
                and abs(confidence-row['confidence']) <= 1e-7
                and dist(point, row['position_m']) <= 1e-9)

    def local_lock(self, proof, anchor):
        require(self.camera_holding and self.zero and self.detector_ready(), 'local_lock_not_parked')
        require(self.zero['limited_ns'] == proof['limited_ns'] and self.still
                and self.still[0] == proof['first_still_ns'] and
                self.still[-1] >= proof['confirmed_ns'], 'local_stop_lost')
        self.guard()
        if monotonic_ns()-self.last_write > 50*MS:
            self.write()
        if len(self.targets) < 3 or not (self.targets[-1][0] == self.lock_watermark == self.target_watermark):
            return None
        exact = []
        for stamp, point, target_rx in self.targets[-3:]:
            saved, fix = self.lock_receipts.get(stamp), self.local_fixes.get(stamp)
            if saved is None or fix is None:
                return None
            row, rx = saved
            depth, info = row['depth_ns'], row['calibration_info_ns']
            if (not self.local_optical_unique(row) or not self.local_target_matches(row, stamp, point)
                    or not proof['confirmed_ns'] < min(stamp, depth, info)
                    or max(stamp, depth, info) > self.sim
                    or not stamp == depth == info
                    or not proof['confirmed_rx_ns'] < row['paired_rx_ns'] <= min(target_rx, rx)
                    or fix[1] <= proof['confirmed_rx_ns'] or fix[3] <= LOCAL_LIDAR_MIN):
                return None
            world = self.local_map_point(fix[2], point)
            if anchor is not None and dist(world, anchor) > .040:
                return None
            exact.append((world, fix, row, point, target_rx, rx))
        first, last = exact[0], exact[-1]
        now = monotonic_ns()
        if (not all(a[2]['rgb_ns'] < b[2]['rgb_ns'] and a[2]['depth_ns'] < b[2]['depth_ns'] and
                    a[2]['paired_rx_ns'] < b[2]['paired_rx_ns'] and a[4] < b[4]
                    for a, b in zip(exact, exact[1:]))
                or last[2]['rgb_ns'] - first[2]['rgb_ns'] < 120*MS
                or any(dist(a[0], last[0]) > .025 for a in exact)
                or not all(fresh(self.sim, last[2][k], 250)
                           for k in ('rgb_ns', 'depth_ns', 'calibration_info_ns'))
                or not all(fresh(now, t, 250) for t in (last[1][1], last[4], last[5]))):
            return None
        self.record('local_rgbd_lock', stop=proof, samples=[
            dict(row, target_rx_ns=target_rx, witness_rx_ns=rx, pose=fix[2],
                 pose_rx_ns=fix[1], nearest_m=fix[3])
            for _, fix, row, _, target_rx, rx in exact])
        return last

    def wait_local_lock(self, proof, anchor=None, *, timeout=2., extra_guard=None):
        found = None

        def ready():
            nonlocal found
            if extra_guard is not None:
                extra_guard()
            if parked:
                stamp, rx, _ = self.pair
                if (self.parked_gap is not None or not fresh(monotonic_ns(), rx, 120)
                        or not self.rack_probe.current(stamp, monotonic_ns())):
                    if monotonic_ns()-self.last_write >= 50*MS:
                        self.write()
                    return False
            found = self.local_lock(proof, anchor)
            return found is not None

        # At a verified dock stop a missed join invalidates the optical
        # window. Stay parked through reacquisition, then recheck all TTLs.
        parked = bool(self.docking and self.arm_task is None and self.camera_holding
                      and self.zero and self.zero['limited_ns'] and self.still
                      and self.passive_motion is None and proof.get('confirmed_ns'))
        self.wait_for(ready, timeout, 'no_fresh_unique_local_tool', require_pair=not parked)
        if parked:
            self.guard()
        return found

    def local_wheel_sample(self):
        # Use the same original joint frame as the rates and STOW guard.
        # A callback can legitimately be ahead of this executor's /clock.
        stamp, rx, _ = self.feedback_at_clock('joint')
        require(fresh(self.sim, stamp, 120) and fresh(monotonic_ns(), rx, 120),
                'stale_local_wheel_angles')
        for sample in reversed(self.local_wheel_angles):
            if sample[:2] == (stamp, rx):
                return sample
        raise ValueError('missing_local_wheel_angles')

    @staticmethod
    def local_wheel_delta(before, after):
        # Four actual ros2_control wheel angles, stock radius/separation.
        lf, lr, rf, rr = (wrap(b-a)*.070 for a, b in zip(before, after))
        left, right = (lf+lr)/2, (rf+rr)/2
        return (left+right)/2, (right-left)/.30

    def local_moving_join(self, anchor, anchor_stamp, used=None, *, parked=False):
        # No older row may renew the velocity lease, even while an
        # independent ROS callback is delivering the newest companion.
        require(self.targets, 'local_lost_optical_lease')
        stamp, point, target_rx = self.targets[-1]
        now = monotonic_ns()
        require(stamp >= anchor_stamp, 'local_lost_optical_lease')
        require(stamp <= self.sim and 0 < target_rx <= now, 'local_future_optical')
        expired = not (fresh(self.sim, stamp, 250) and fresh(now, target_rx, 250))
        if stamp != self.lock_watermark or stamp != self.target_watermark or stamp not in self.lock_receipts:
            require(not expired, 'local_lost_optical_lease')
            return None
        saved = self.lock_receipts[stamp]
        require(saved is not None, 'local_optical_duplicate')
        row, rx = saved
        depth, info, paired = (row[k] for k in ('depth_ns', 'calibration_info_ns', 'paired_rx_ns'))
        require(self.local_optical_unique(row) and self.local_target_matches(row, stamp, point),
                'local_optical_ambiguity')
        require(stamp == depth == info and paired <= min(rx, target_rx),
                'local_unmatched_optical_pair')
        if stamp not in self.local_fixes:
            require(not expired, 'local_lost_optical_lease')
            return None
        fix = self.local_fixes[stamp]
        require(all(0 < t <= now for t in (paired, rx, fix[1])), 'local_future_optical')
        require(dist(self.local_map_point(fix[2], point), anchor) <= .040, 'local_tool_identity_changed')
        identity = stamp, depth, paired, info, target_rx, rx, fix[1]
        # Exact RGB, depth and calibration stamps are equal above. Aged
        # constituents may brake/recover only the same positively-used join.
        if expired or not all(fresh(now, t, 250) for t in (paired, rx, fix[1])):
            reason = 'local_lost_optical_lease' if expired else 'local_optical_receipt_expired'
            if identity == used:
                raise MissingLocalRenewal(reason)
            if parked:
                raise ExpiredParkedOptical(reason, identity)
            raise ValueError(reason)
        return identity

    def local_segment(self, kind, optical, anchor):
        _, fix, raw, point, _, _ = optical
        start = fix[2]
        _, current, _ = self.guard()
        require(self.camera_holding and self.detector_ready() and
                dist(current[:2], start[:2]) <= .008 and abs(wrap(current[2]-start[2])) <= .03,
                'local_admission_pose_moved')
        bearing, yaw = atan2(point[1], point[0]), start[2]
        if kind == 'yaw':
            require(.025 < abs(bearing) <= .220, 'local_optical_bearing_scope')
            aim, end = yaw+bearing, start[:2]
        else:
            require(kind == 'forward' and abs(bearing) <= .050, 'local_forward_not_aligned')
            aim, end = yaw, (start[0]+LOCAL_LIMIT*cos(yaw), start[1]+LOCAL_LIMIT*sin(yaw))
        wheels_before = self.local_wheel_sample()
        field = swept_clearance(self.grid, (start[:2], end))
        # A3's unknown-yaw cargo envelope (20cm stock cube + estimate reserve).
        target = hypot(*point[:2]) - (LOCAL_LIMIT if kind == 'forward' else 0.) - HULL - (sqrt(2)*.10 + .025)
        require(min(field, target) > RESERVE, 'local_swept_clearance')
        self.record('local_motion_admitted', phase=kind, source_rgb_ns=raw['rgb_ns'],
                    body_point=point, aim_yaw=aim, start=start, planned_xy=end,
                    clearance_m=min(field, target), detector_gid=self.gids['pub:'+TARGET],
                    receipt_gid=self.gids['pub:'+LOCK_RECEIPT])
        self.write()
        self.zero = None
        self.camera_holding = False
        self.local_phase = kind
        self.local_turn_sign = 1 if bearing >= 0 else -1
        last_stamp = 0
        last_optical = (0, 0, 0)
        deadline = monotonic() + (4.5 if kind == 'yaw' else 10.)
        bout_cap = LOCAL_YAW_BOUTS if kind == 'yaw' else LOCAL_FORWARD_BOUTS
        recovered = False
        drive_left = 4_000*MS
        drive_open = self.last_write
        chunk, bouts = 1, 0
        chunk_reached = bout_moved = False
        budget_stop = None

        def yaw_bounds(pose, wheel_travel, wheel_yaw):
            require(dist(pose[:2], start[:2]) <= .015 and abs(wrap(pose[2]-yaw)) <= .245 and
                    abs(wheel_travel) <= .006 and abs(wheel_yaw) <= .245,
                    'local_yaw_deviation')

        def forward_bounds(pose, wheel_travel, wheel_yaw):
            dx, dy = pose[0]-start[0], pose[1]-start[1]
            along = dx*cos(yaw)+dy*sin(yaw)
            require(-.010 <= along <= LOCAL_LIMIT and hypot(dx, dy) <= LOCAL_LIMIT
                    and abs(-dx*sin(yaw)+dy*cos(yaw)) <= .010 and abs(wrap(aim-pose[2])) <= .06
                    and -.004 <= wheel_travel <= .045 and abs(wheel_yaw) <= .055,
                    'local_forward_deviation')
            return along

        def recovery_guard(parked_stop=None):
            require(monotonic() < deadline, 'local_' + kind + '_timeout')
            stamp, pose, rates = self.guard()
            require(self.detector_ready() and self.local_fixes[stamp][3] > LOCAL_LIDAR_MIN,
                    'local_' + kind + '_recovery_guard')
            delta = self.local_wheel_delta(wheels_before[2], self.local_wheel_sample()[2])
            (yaw_bounds if kind == 'yaw' else forward_bounds)(pose, *delta)
            if self.targets:
                newest = self.targets[-1][0]
                if (newest > last_optical[0] and fresh(self.sim, newest, 250) and
                        newest == self.target_watermark == self.lock_watermark):
                    # A joined conflict is fatal even while the base is parked.
                    try:
                        self.local_moving_join(anchor, raw['rgb_ns'], parked=parked_stop is not None)
                    except ExpiredParkedOptical as error:
                        # Discard only within this same measured zero hold,
                        # never while braking or while moving.
                        stop = parked_stop
                        source, _, paired_rx, _, target_rx, witness_rx, pose_rx = error.identity
                        out_stamp, out_rx, limited = self.feedback_at_clock('output')
                        require(kind == 'forward' and stop and self.local_recovering and self.camera_holding
                                and self.zero and self.still
                                and self.zero['limited_ns'] == stop['limited_ns']
                                and self.zero['limited_rx_ns'] == stop['limited_rx_ns']
                                and self.still[0] == stop['first_still_ns']
                                and self.still[-1] >= stop['confirmed_ns']
                                and out_stamp >= stop['limited_ns'] and out_rx >= stop['limited_rx_ns']
                                and fresh(self.sim, out_stamp, 120) and fresh(monotonic_ns(), out_rx, 120)
                                and sum(map(abs, limited)) < 1e-8 and max(map(abs, rates)) <= .12
                                and source > max(self.vision_floor_ns, stop['confirmed_ns'])
                                and min(paired_rx, target_rx, witness_rx, pose_rx) > stop['confirmed_rx_ns']
                                and self.local_fixes[source][3] > LOCAL_LIDAR_MIN, str(error))
                        self.targets.clear()
                        self.lock_receipts.clear()
                        self.target_confidence.clear()
                        self.record('local_forward_parked_optical_discarded', source_rgb_ns=source,
                                    paired_rx_ns=paired_rx, reason=str(error), stop=stop)
            return pose

        def charge_forward_stop(proof):
            nonlocal drive_left
            if kind == 'forward':
                # Charge the opening through the original controller's zero,
                # never just through publication of the braking command.
                require(drive_open <= proof['command_rx_ns'] < proof['limited_rx_ns'],
                        'local_forward_uncausal_brake')
                drive_left -= proof['limited_rx_ns'] - drive_open
                self.record('local_forward_drive_budget', remaining_ns=drive_left, stop=proof)
                require(drive_left >= 0, 'local_forward_drive_budget')

        def tracking():
            nonlocal last_stamp, last_optical, chunk_reached, bouts, bout_moved
            require(monotonic() < deadline, 'local_' + kind + '_timeout')
            if monotonic_ns()-self.last_write >= 200*MS:
                raise MissingLocalRenewal('local_renewal_timeout')
            stamp, pose, _ = self.guard()
            require(self.detector_ready(), 'local_detector_lost')
            optical = self.local_moving_join(anchor, raw['rgb_ns'], last_optical)
            require(self.local_fixes[stamp][3] > LOCAL_LIDAR_MIN, 'local_obstacle')
            wheel_travel, wheel_yaw = self.local_wheel_delta(wheels_before[2], self.local_wheel_sample()[2])
            if kind == 'yaw':
                yaw_bounds(pose, wheel_travel, wheel_yaw)
                error = wrap(aim-pose[2])
                if abs(error) <= .022:
                    # Never chase a new aim. Stop at the frozen heading even
                    # if optics do not yet agree; the post-stop gate still holds.
                    if error*self.local_turn_sign <= .004:
                        return True
                    if optical is not None and optical[0] <= stamp:
                        # The joined row and its original P11 pose are fresh.
                        # Project that observed point into current P11 heading.
                        observed = self.local_fixes[optical[0]][2]
                        tx, ty = self.local_map_point(observed, self.targets[-1][1])
                        current_bearing = wrap(atan2(ty-pose[1], tx-pose[0])-pose[2])
                        if abs(current_bearing) <= .045:
                            return True
                require(error*self.local_turn_sign > 0, 'local_yaw_overshoot')
                if wheel_yaw*self.local_turn_sign >= chunk*LOCAL_YAW_CHUNK:
                    chunk_reached = True
                    return True
                v, w = 0., clip(2.5*error, LOCAL_TURN)
            else:
                along = forward_bounds(pose, wheel_travel, wheel_yaw)
                # Reserve one feedback freshness interval for causal braking.
                if (along >= .034 or wheel_travel >= .040
                        or monotonic_ns()-drive_open >= drive_left-120*MS):
                    return True
                if wheel_travel >= chunk*LOCAL_FORWARD_CHUNK:
                    chunk_reached = True
                    return True
                v, w = min(LOCAL_SPEED, max(.006, .034-along)), 0.
            if optical is not None and optical[0] > last_optical[0]:
                require(optical[1] > last_optical[1] and optical[2] > last_optical[2],
                        'replayed_local_depth_or_receipt')
                if self.pending is None and stamp > last_stamp:
                    if not bout_moved:
                        require(bouts < bout_cap, 'local_' + kind + '_bout_budget')
                        bouts += 1
                        bout_moved = True
                    self.write(v, w)
                    last_stamp, last_optical = stamp, optical
            return False

        try:
            while True:
                try:
                    self.wait_for(tracking, deadline-monotonic(), 'local_' + kind + '_timeout')
                except MissingLocalRenewal as error:
                    self.write()
                    if (not self.targets or
                            not self.targets[-1][0] == self.target_watermark == self.lock_watermark ==
                            last_optical[0] or not self.lock_receipts.get(last_optical[0])):
                        raise ValueError(str(error)) from error
                    # The 200ms watchdog writes zero before validating any
                    # potential recovery; it uses the same exact lease identity.
                    try:
                        eligible = self.local_moving_join(anchor, raw['rgb_ns'], last_optical)
                    except MissingLocalRenewal:
                        eligible = last_optical  # Checked exact identity before expiry.
                    require(eligible == last_optical, str(error))
                    self.local_recovering = True
                    final_forward_bout = kind == 'forward' and bouts >= bout_cap
                    if not final_forward_bout and (recovered or bouts >= bout_cap):
                        # The one recovery and total bout cap are independent.
                        # A terminal fault stop grants no additional authority.
                        try:
                            recovery_guard()
                            final_stop = self.stop(timeout=min(.60, deadline-monotonic()),
                                                   extra_guard=recovery_guard)
                            charge_forward_stop(final_stop)
                            self.record('local_' + kind + '_renewal_terminal_stop', reason=str(error),
                                        last_rgb_ns=last_optical[0], stop=final_stop)
                        except Exception as failure:
                            self.record('local_' + kind + '_renewal_terminal_stop_incomplete', reason=str(error),
                                        detail=type(failure).__name__ + ': ' + str(failure))
                        raise ValueError(str(error)) from error
                    recovered = True
                    recovery_guard()
                    self.record('local_' + kind + '_renewal_lost', last_rgb_ns=last_optical[0], reason=str(error),
                                deadline_rx_ns=int(deadline * 1_000_000_000))
                else:
                    if not chunk_reached:
                        break
                    self.write()
                    self.local_recovering = True
                    recovery_guard()
                # The wheel marks are cumulative from the original start.
                # A renewal gap never advances the mark or resets the deadline.
                mark = chunk*(LOCAL_YAW_CHUNK if kind == 'yaw' else LOCAL_FORWARD_CHUNK)
                mark_key = 'wheel_mark_rad' if kind == 'yaw' else 'wheel_mark_m'
                event = 'local_' + kind + ('_chunk' if chunk_reached else '_renewal')
                held = self.stop(timeout=min(.60, deadline-monotonic()), extra_guard=recovery_guard)
                charge_forward_stop(held)
                self.camera_holding = True
                self.targets.clear()
                self.lock_receipts.clear()
                self.target_confidence.clear()
                self.vision_floor_ns = self.sim + RGBD_PAIR_SLOP_NS
                self.record(event + '_stopped', stop=held, vision_floor_ns=self.vision_floor_ns,
                            bout=bouts, **{mark_key: mark})
                if bouts >= bout_cap or (kind == 'forward' and
                                         (drive_left <= 120*MS or (chunk_reached and chunk >= bout_cap))):
                    # A completed planned stop can be the final stop, but it
                    # can never reopen yaw authority or bypass terminal vision.
                    budget_stop = held
                    break
                relock_guard = (lambda: recovery_guard(held)) if kind == 'forward' else recovery_guard
                joined = self.wait_local_lock(held, anchor, timeout=min(1., deadline-monotonic()),
                                              extra_guard=relock_guard)
                current = recovery_guard()
                require(joined[2]['rgb_ns'] > self.vision_floor_ns, 'local_' + kind + '_recovery_replay')
                if kind == 'forward':
                    observed = joined[1][2]
                    tx, ty = self.local_map_point(observed, joined[3])
                    live_bearing = wrap(atan2(ty-current[1], tx-current[0])-current[2])
                    require(abs(atan2(joined[3][1], joined[3][0])) <= .050
                            and abs(live_bearing) <= .050, 'local_forward_not_aligned')
                    dx, dy = current[0]-start[0], current[1]-start[1]
                    remaining = max(0., LOCAL_LIMIT - max(0., dx*cos(yaw)+dy*sin(yaw)))
                    ray_end = (current[0]+remaining*cos(current[2]), current[1]+remaining*sin(current[2]))
                    field = swept_clearance(self.grid, (current[:2], ray_end))
                    target = hypot(tx-current[0], ty-current[1]) - remaining - HULL - (sqrt(2)*.10 + .025)
                    require(min(field, target) > RESERVE, 'local_swept_clearance')
                self.record(event + '_requalified', rgb_ns=joined[2]['rgb_ns'], stop=held, bout=bouts,
                            deadline_rx_ns=int(deadline * 1_000_000_000), **{mark_key: mark})
                if chunk_reached:
                    if kind == 'yaw':
                        position = joined[1][2][:2]
                        field = swept_clearance(self.grid, (position, position))
                        target = hypot(*joined[3][:2]) - HULL - (sqrt(2)*.10 + .025)
                        require(min(field, target) > RESERVE, 'local_swept_clearance')
                    chunk += 1
                    chunk_reached = False
                bout_moved = False
                if kind == 'forward':
                    # The wait's parked exception is unavailable when
                    # reopening; require the same newest, fully fresh join.
                    latest = self.local_moving_join(anchor, joined[2]['rgb_ns'])
                    require(latest and latest[0] == joined[2]['rgb_ns'], 'local_forward_recovery_replay')
                self.write()
                drive_open = self.last_write
                self.zero = None
                self.camera_holding = self.local_recovering = False
            if budget_stop is not None:
                proof = budget_stop
            elif kind == 'forward':
                proof = self.stop(timeout=min(.60, deadline-monotonic()), extra_guard=recovery_guard)
                charge_forward_stop(proof)
            else:
                proof = self.stop()
        except LocalOpticalAmbiguity as error:
            # Movement is cancelled, but a valid stock Target with several
            # raw rows is not a clock, actuator, or sensor-ownership fault.
            # Keep the old local output limits during a bounded zero-only tail.
            self.write()
            if self.local_recovering:
                raise ValueError(str(error)) from error
            self.local_stop_only = True
            try:
                stamp, _, _ = self.guard()
                require(self.detector_ready() and self.local_fixes[stamp][3] > LOCAL_LIDAR_MIN,
                        'local_ambiguity_stop_guard')
                blocked_stop = self.stop(timeout=.60)
                stamp, _, _ = self.guard()
                require(self.detector_ready() and self.local_fixes[stamp][3] > LOCAL_LIDAR_MIN,
                        'local_ambiguity_stop_guard')
                self.record('local_ambiguity_stop', phase=kind, stop=blocked_stop)
            except Exception as failure:
                self.record('local_ambiguity_stop_incomplete', phase=kind,
                            reason=type(failure).__name__ + ': ' + str(failure))
            finally:
                self.local_stop_only = False
            raise ValueError(str(error)) from error
        except BaseException:
            self.write()
            raise
        finally:
            self.local_phase = None
            self.local_recovering = False
        self.camera_holding = True
        self.targets.clear()
        self.lock_receipts.clear()
        self.target_confidence.clear()
        self.vision_floor_ns = self.sim + RGBD_PAIR_SLOP_NS
        self.record('local_motion_stopped', phase=kind, stop=proof, vision_floor_ns=self.vision_floor_ns)
        if kind == 'forward':
            # Final optical proof is still stationary, and any authentic
            # conflict remains fatal. No tracking loop can reopen here.
            self.local_phase = 'forward'
            self.local_recovering = True
            try:
                relock = self.wait_local_lock(proof, anchor, timeout=min(2., deadline-monotonic()),
                                              extra_guard=recovery_guard)
                recovery_guard()
            finally:
                self.local_phase = None
                self.local_recovering = False
        elif budget_stop is None:
            relock = self.wait_local_lock(proof, anchor)
        else:
            def within_yaw_budget():
                require(monotonic() < deadline, 'local_yaw_bout_budget')

            try:
                relock = self.wait_local_lock(proof, anchor, timeout=min(2., deadline-monotonic()),
                                              extra_guard=within_yaw_budget)
            except RuntimeError as error:
                if str(error) != 'no_fresh_unique_local_tool':
                    raise
                raise ValueError('local_yaw_bout_budget') from error
            within_yaw_budget()
            recovery_guard()
            within_yaw_budget()
        finish, wheels_after = relock[1][2], self.local_wheel_sample()
        require(wheels_after[0] >= proof['confirmed_ns'] and wheels_after[1] >= proof['confirmed_rx_ns'],
                'local_unmeasured_final_wheels')
        travel, turned = self.local_wheel_delta(wheels_before[2], wheels_after[2])
        dx, dy = finish[0]-start[0], finish[1]-start[1]
        if kind == 'yaw':
            require(abs(wrap(finish[2]-aim)) <= .050 and
                    abs(atan2(relock[3][1], relock[3][0])) <= .050 and hypot(dx, dy) <= .015
                    and abs(travel) <= .006 and .025 <= turned*self.local_turn_sign <= .245
                    and abs(wrap(finish[2]-yaw)-turned) <= .065,
                    'local_yaw_bout_budget' if budget_stop is not None else 'local_yaw_stop_not_aligned')
        else:
            require(.020 <= dx*cos(yaw)+dy*sin(yaw) <= LOCAL_LIMIT and hypot(dx, dy) <= LOCAL_LIMIT
                    and abs(-dx*sin(yaw)+dy*cos(yaw)) <= .010 and abs(wrap(finish[2]-aim)) <= .060
                    and hypot(*point[:2])-hypot(*relock[3][:2]) >= .015 and .015 <= travel <= LOCAL_LIMIT
                    and abs(turned) <= .065, 'local_forward_not_measured')
            if self.face_out is not None:
                self.face_stop = proof, anchor, finish
        self.record('local_phase_proved', phase=kind, start=start, finish=finish, stop=proof,
                    relock_rgb_ns=relock[2]['rgb_ns'], travel_m=dist(start[:2], finish[:2]),
                    wheel_travel_m=travel, wheel_yaw_rad=turned, wheels_before=wheels_before, wheels_after=wheels_after)
        return relock

    def align_and_step(self):
        require(self.local_opt and self.summary['visual_lock'], 'local_without_stock_view_lock')
        self.summary.update(visual_alignment=False, visual_step=False)
        prior = self.summary.get('camera_stop_recovered', self.summary['stop'])
        initial = self.wait_local_lock(prior)
        anchor = initial[0]
        aligned = self.local_segment('yaw', initial, anchor)
        self.summary['visual_alignment'] = True
        self.local_segment('forward', aligned, anchor)
        self.summary['visual_step'] = True

    def stationary_face_camera_ready(self):
        # Retain only the three singleton publisher GIDs first pinned by
        # observe(); this phase cannot discover replacement image sources.
        return all(self.gids.get('pub:'+topic) and self.endpoint(topic, CAMERA_BRIDGE, typ)
                   for topic, typ, _ in CAMERA_TOPICS)

    def observe_faces_at_view(self):
        require(self.face_stage in ('nav_view', 'predock') and self.local_opt and self.camera_holding
                and self.summary['navigation'] and self.summary['visual_lock'] and self.local_phase is None
                and not self.summary.get('visual_alignment') and not self.summary.get('visual_step'),
                'stationary_face_without_navigation_stop')
        self.summary.update(face_observation_stage='nav_view', face_geometry_observed=False,
                            face_calibration_certified=False, visual_alignment=False, visual_step=False)

        def at_view():
            require(self.camera_holding and self.stationary_face_camera_ready() and self.detector_ready(),
                    'stationary_face_camera_source_lost')
            stamp, pose, rates = self.guard()
            require(self.local_fixes[stamp][3] > LOCAL_LIDAR_MIN and max(map(abs, rates)) <= .12
                    and dist(pose[:2], VIEW[:2]) <= .015 and abs(wrap(pose[2]-VIEW[2])) <= .050,
                    'stationary_face_base_drift')
            return stamp, pose

        prior = self.summary.get('camera_stop_recovered', self.summary['stop'])
        initial = self.wait_local_lock(prior, extra_guard=at_view)
        anchor = initial[0]
        latest = self.local_moving_join(anchor, initial[2]['rgb_ns'])
        require(latest and latest[0] == initial[2]['rgb_ns'], 'stationary_face_initial_optical_unbound')
        # Keep the same held view and prove a new zero before starting the
        # unchanged 1.5s capture fence; camera startup may have used the old one.
        self.local_phase = 'face'
        self.local_recovering = True
        try:
            proof = self.stop(timeout=.60, extra_guard=at_view)

            def new_view_fix():
                stamp, _ = at_view()
                if monotonic_ns()-self.last_write >= 50*MS:
                    self.write()
                return (stamp > proof['confirmed_ns'] and
                        self.local_fixes[stamp][1] > proof['confirmed_rx_ns'])

            self.wait_for(new_view_fix, .35, 'no_post_stop_stationary_face_pose')
            stamp, pose = at_view()
            require(stamp > proof['confirmed_ns'] and self.local_fixes[stamp][1] > proof['confirmed_rx_ns'],
                    'no_post_stop_stationary_face_pose')
            self.face_stop = proof, anchor, pose
            self.targets.clear()
            self.lock_receipts.clear()
            self.target_confidence.clear()
            self.vision_floor_ns = self.sim+RGBD_PAIR_SLOP_NS
            self.record('stationary_face_view_stop', stop=proof, prior_stop=prior, pose=pose,
                        pose_stamp_ns=stamp, pose_rx_ns=self.local_fixes[stamp][1],
                        initial_rgb_ns=initial[2]['rgb_ns'], map_anchor=anchor)
        finally:
            self.local_phase = None
            self.local_recovering = False
        return self.observe_stationary_faces()

    def observe_stationary_faces(self):
        self.summary.update(face_geometry_observed=False, face_calibration_certified=False,
                            face_capture_sealed=False)
        at_nav_view = self.face_stage in ('nav_view', 'predock')
        entry_proved = (self.summary.get('face_observation_stage') == 'nav_view' if at_nav_view
                        else self.summary['visual_step'])
        require(entry_proved and self.camera_holding and self.face_stop,
                'stationary_face_without_navigation_stop' if at_nav_view else 'stationary_face_without_forward_stop')
        proof, anchor, finish = self.face_stop
        run = secrets.token_hex(16)
        began = monotonic_ns()
        deadline = min(began+1_300*MS, proof['confirmed_rx_ns']+1_500*MS)
        # Nominal stock 480x270 / 1.2rad HFOV and base-to-optical URDF.
        # These are identity checks on the measured input, not error bounds.
        focal = 240*cos(.6)/sin(.6)
        native_k = (focal, 0., 240., 0., focal, 135., 0., 0., 1.)
        sp, cp = sin(.75), cos(.75)
        native_rotation = (0., -sp, cp, -1., 0., 0., 0., -cp, -sp)

        def steady():
            now = monotonic_ns()
            require(now < deadline and self.camera_holding and self.zero and self.still
                    and self.zero['limited_ns'] == proof['limited_ns']
                    and self.zero['limited_rx_ns'] == proof['limited_rx_ns']
                    and self.still[0] == proof['first_still_ns']
                    and self.still[-1] >= proof['confirmed_ns'] and self.detector_ready(),
                    'stationary_face_stop_lost')
            require(self.stationary_face_camera_ready(), 'stationary_face_camera_source_lost')
            stamp, pose, rates = self.guard()
            out_stamp, out_rx, limited = self.feedback_at_clock('output')
            require(out_stamp >= proof['limited_ns'] and out_rx >= proof['limited_rx_ns']
                    and sum(map(abs, limited)) < 1e-8, 'stationary_face_stop_lost')
            require(self.local_fixes[stamp][3] > LOCAL_LIDAR_MIN and max(map(abs, rates)) <= .12
                    and dist(pose[:2], finish[:2]) <= .015 and abs(wrap(pose[2]-finish[2])) <= .050
                    and (not at_nav_view or (dist(pose[:2], VIEW[:2]) <= .015
                                             and abs(wrap(pose[2]-VIEW[2])) <= .050)),
                    'stationary_face_base_drift')
            now = monotonic_ns()
            require(now < deadline, 'stationary_face_stop_lost')
            if now-self.last_write >= 50*MS:
                self.write()
            return now

        steady()
        request = dict(run_id=run, after_ns=self.sim+RGBD_PAIR_SLOP_NS,
                       after_rx_ns=monotonic_ns(), deadline_rx_ns=deadline)
        if at_nav_view:
            request['observation_stage'] = 'nav_view'
        payload = json.dumps(request, separators=(',', ':'))
        mac = hmac.digest(self.lock_key, b'm1-face-request:' + payload.encode(), 'sha256').hex()
        pending_request = self.face_out / 'request.tmp'
        with pending_request.open('x') as request_file:
            json.dump([payload, mac], request_file)
        pending_request.replace(self.face_out / 'request.json')
        self.record('stationary_face_requested', stop=proof,
                    camera_model_sha256=hashlib.sha256((self.out / 'm1.urdf.xacro').read_bytes()).hexdigest(),
                    request_sha256=hashlib.sha256(payload.encode()).hexdigest(),
                    camera_graph_gids={topic: self.gids['pub:'+topic] for topic, _, _ in CAMERA_TOPICS},
                    **request)
        bound = []

        def ready():
            now = steady()
            stem = self.face_out / f'face-{len(bound)}'
            descriptor = stem.with_suffix('.json')
            if not descriptor.is_file():
                return False
            with descriptor.open('rb') as source:
                body, signature = json.loads(source.read(8193))
            digest = hmac.digest(self.lock_key, b'm1-face-evidence:' + body.encode(), 'sha256').hex()
            require(hmac.compare_digest(signature, digest), 'unbound_native_face_capture')
            src = json.loads(body)
            stamp = src['rgb_ns']
            require(src['run_id'] == run and stamp > request['after_ns']
                    and stamp == src['depth_ns'] == src['info_ns'] == src['tf_lookup_ns']
                    and src['tf_parent'] == 'base_footprint'
                    and src['tf_child'] == src['frame'] == 'camera_optical_frame'
                    and src['tf_returned_ns'] in (0, stamp)
                    and request['after_rx_ns'] < src['paired_rx_ns'] <= src['capture_rx_ns'] <= now
                    and (not bound or stamp > bound[-1].rgb_ns) and fresh(now, src['paired_rx_ns'], 180),
                    'invalid_native_face_capture')
            witness = self.lock_receipts.get(stamp)
            target = next((v for v in self.targets if v[0] == stamp), None)
            fix = self.local_fixes.get(stamp)
            if stamp > self.sim or not witness or not target or not fix:
                return False
            stock, witness_rx = witness
            content = json.dumps(stock, separators=(',', ':'), allow_nan=False).encode()
            require(fresh(self.sim, stamp, 180) and fresh(now, witness_rx, 180)
                    and fresh(now, target[2], 180) and fresh(now, fix[1], 180)
                    and min(witness_rx, target[2], fix[1]) > proof['confirmed_rx_ns']
                    and self.local_optical_unique(stock) and self.local_target_matches(stock, stamp, target[1])
                    and src['target'] == stock['position_m'] and src['paired_rx_ns'] == stock['paired_rx_ns']
                    and hashlib.sha256(content).hexdigest() == src['stock_sha256']
                    and fix[3] > LOCAL_LIDAR_MIN and dist(self.local_map_point(fix[2], target[1]), anchor) <= .040,
                    'native_face_target_changed')
            x0, y0, x1, y1 = src['crop']
            require(all(type(v) is int for v in src['crop']) and src['native_size'] == [480, 270]
                    and 0 <= x0 < x1 <= 480 and 0 <= y0 < y1 <= 270
                    and src['rgb']['encoding'] == 'rgb8' and src['depth']['encoding'] == '32FC1',
                    'invalid_face_raster_layout')
            n = (x1-x0)*(y1-y0)
            with stem.with_suffix('.rgbd').open('rb') as source:
                raster = source.read(n*7+1)
            require(len(raster) == n*7 and hashlib.sha256(raster).hexdigest() == src['raster_sha256'],
                    'native_face_raster_changed')
            require(type(src['depth']['bigendian']) is bool, 'invalid_face_raster_layout')
            qx, qy, qz, qw = src['quaternion']
            require(abs(hypot(qx, qy, qz, qw)-1.) <= 1e-6, 'invalid_face_camera_rotation')
            rotation = (1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw),
                        2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw),
                        2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy))
            expected = (*native_k, .245, 0., .530, *native_rotation)
            measured = (*src['k'], *src['translation'], *rotation)
            require(len(src['k']) == 9 and len(src['translation']) == 3
                    and all(abs(a-b) <= 1e-6 for a, b in zip(measured, expected)),
                    'native_face_camera_profile_changed')
            now = steady()
            require(fresh(self.sim, stamp, 180) and fresh(now, src['paired_rx_ns'], 180),
                    'stationary_face_capture_expired')
            require(all(fresh(now, t, 180) for t in (target[2], witness_rx, fix[1])),
                    'stationary_face_capture_expired')
            capture = BoundFace(stamp, hashlib.sha256(body.encode()).hexdigest(), src['raster_sha256'],
                                tuple(fix[2]), (x0, y0, x1, y1), tuple(src['bbox']), tuple(src['target']),
                                tuple(src['k']), tuple(src['translation']), rotation,
                                src['depth']['bigendian'], raster)
            bound.append(capture)
            self.record('stationary_face_bound', **capture.identity(), crop=capture.crop,
                        paired_rx_ns=src['paired_rx_ns'], target_rx_ns=target[2],
                        witness_rx_ns=witness_rx, pose_rx_ns=fix[1], pose=capture.pose)
            return len(bound) == 3

        # Detector ambiguity is still fatal here, and no motion is permitted.
        self.local_phase = 'face'
        self.local_recovering = True
        try:
            self.wait_for(ready, (deadline-monotonic_ns())/1e9, 'no_fresh_stationary_faces')
            seal_rx = steady()
            require(len(bound) == 3 and fresh(self.sim, bound[-1].rgb_ns, 180), 'stationary_face_capture_expired')
            seal = FaceSeal(run, self.sim, seal_rx, tuple(bound))
            self.record('stationary_face_capture_sealed', run_id=run, stop=proof, seal_rx_ns=seal_rx,
                        frames=[frame.identity() for frame in seal.frames])
            self.summary['face_capture_sealed'] = True
            return seal
        finally:
            self.local_phase = None
            self.local_recovering = False

    def predock_first_motion_source(self):
        launch = self.predock_first_optic
        require(launch and self.vision_floor_ns is not None
                and self.stationary_face_camera_ready() and self.detector_ready(), 'predock_first_optical_unbound')
        anchor, earliest_rgb, stopped, stopped_rx = launch
        latest = self.local_moving_join(anchor, earliest_rgb)
        require(latest and min(latest[0], latest[1], latest[3]) > max(stopped, self.vision_floor_ns)
                and min(latest[2], *latest[4:]) > stopped_rx
                and self.local_fixes[latest[0]][3] > LOCAL_LIDAR_MIN, 'predock_first_optical_unbound')
        return latest

    def predock_scan_current(self, stamp):
        now = monotonic_ns()
        latest = self.predock_scan
        require(self.predock_scope and latest and latest[2] > LOCAL_LIDAR_MIN
                and fresh(now, latest[1], 250) and latest[0] >= stamp, 'predock_no_current_scan')
        if latest[0] != stamp or self.pending is not None:
            return False  # Do not renew on the older pair while joining.
        require(fresh(self.sim, stamp, 250) and self.scans.get(stamp) == latest[1:],
                'predock_raw_scan_unbound')
        return True

    def predock_account(self, *, require_current=False):
        meter = self.predock_meter
        stamp, rx, pose = self.pair
        if stamp > meter['pose_stamp']:
            meter['pose_m'] += dist(pose[:2], meter['pose_xy'])
            meter['pose_stamp'], meter['pose_rx'], meter['pose_xy'] = stamp, rx, pose[:2]
        for wheel in self.local_wheel_angles:
            prev = meter['wheel']
            if not prev[0] < wheel[0] <= self.sim:
                continue
            require(fresh(wheel[0], prev[0], 120) and 0 < wheel[1]-prev[1] < 120*MS
                    and max(abs(wrap(b-a)) for a, b in zip(prev[2], wheel[2])) <= .120,
                    'predock_wheel_distance_gap')
            meter['wheel_m'] += abs(self.local_wheel_delta(prev[2], wheel[2])[0])
            meter['wheel'] = wheel
        if require_current:
            current = self.local_wheel_sample()
            require(current[:2] == meter['wheel'][:2] and meter['pose_stamp'] == stamp
                    and meter['pose_rx'] == rx, 'predock_distance_not_current')
        caps = meter['pose_m'], meter['wheel_m']
        if max(caps) > PREDOCK_MAX_PATH:
            self.write()
            self.record('predock_actual_distance_exceeded', **self.predock_travel_evidence(update=False))
            raise ValueError('predock_actual_distance_exceeded')
        return caps

    def predock_travel_evidence(self, *, update=True):
        if update:
            self.predock_account(require_current=True)
        meter = self.predock_meter
        return dict(p11_travel_m=meter['pose_m'], wheel_travel_m=meter['wheel_m'],
                    travel_pose_source_ns=meter['pose_stamp'], travel_pose_rx_ns=meter['pose_rx'],
                    travel_wheel_source_ns=meter['wheel'][0], travel_wheel_rx_ns=meter['wheel'][1])

    def wait_predock_held_scan(self, proof, reference):
        def ready():
            stamp, _ = self.predock_held_pose(proof, reference)
            return self.predock_scan_current(stamp)
        self.wait_for(ready, .35, 'predock_no_current_scan')
        stamp, pose = self.predock_held_pose(proof, reference)
        require(self.predock_scan_current(stamp), 'predock_no_current_scan')
        return stamp, pose

    def predock_held_pose(self, proof, reference):
        stamp, pose, rates = self.guard()
        limited_ns, limited_rx, limited = self.feedback_at_clock('output')
        require(self.camera_holding and self.zero and self.still and
                self.zero['limited_ns'] == proof['limited_ns']
                and self.zero['limited_rx_ns'] == proof['limited_rx_ns']
                and self.still[0] == proof['first_still_ns'] and self.still[-1] >= proof['confirmed_ns']
                and limited_ns >= proof['limited_ns'] and limited_rx >= proof['limited_rx_ns']
                and sum(map(abs, limited)) < 1e-8 and max(map(abs, rates)) <= .12
                and self.local_fixes[stamp][3] > LOCAL_LIDAR_MIN
                and dist(pose[:2], reference[:2]) <= .008 and abs(wrap(pose[2]-reference[2])) <= .030,
                'predock_stop_or_pose_lost')
        if monotonic_ns()-self.last_write >= 50*MS:
            self.write()
        return stamp, pose

    def predock_clear_leg(self, start, end, yaw):
        require(.015 < dist(start, end) <= PREDOCK_MAX_PATH and self.grid.cell(start) is not None
                and self.grid.cell(end) is not None, 'predock_invalid_grid_endpoint')
        points = (start, end)
        clearance = swept_clearance(self.grid, points)
        require(clearance > RESERVE + PREDOCK_CUSHION, 'predock_uncertain_swept_tube')
        # This is an independently swept straight stock map segment, not a
        # claimed A* result or positive clearance from an optical fit.
        return Route(start, end, yaw, clearance, (), points)

    def observe_predock(self):
        self.predock_scope = True
        try:
            self.run_predock()
        finally:
            self.predock_scope = False
            self.predock_meter = self.predock_deadline = None
            self.predock_first_optic, self.predock_first_written = None, False

    def run_predock(self):
        self.summary.update(predock_observation_reached=False, predock_target_reconfirmed=False,
                            predock_perpendicular_verified=False, predock_absolute_calibrated=False)
        self.record('predock_observation_started', motion_before_proposal=False)
        seal = self.observe_faces_at_view()
        proof, anchor, reference = self.face_stop
        results = Queue(maxsize=1)

        def fit_once():
            # The worker owns only immutable native bytes; no ROS/node state.
            try:
                results.put(fit_sealed_faces(seal))
            except Exception as error:
                results.put(error)

        Thread(target=fit_once, name='m1-held-face-fit', daemon=True).start()
        fit = None

        def held():
            require(self.stationary_face_camera_ready() and self.detector_ready(), 'predock_camera_source_lost')
            return self.predock_held_pose(proof, reference)

        def result_ready():
            nonlocal fit
            held()
            try:
                fit = results.get_nowait()
            except Empty:
                return False
            if isinstance(fit, Exception):
                raise fit
            return True

        self.local_phase = 'face'
        self.local_recovering = True
        try:
            self.wait_for(result_ready, 1.5, 'predock_nominal_fit_timeout')
            self.summary.update(fit)
            self.summary['face_geometry_analysis']['analysis_mode'] = 'held_proposal_no_authority'
            face = fit['face_geometry_analysis']['frames'][-1]
            fit_pose, geometry = face['pose'], face['geometry']
            center = self.local_map_point(fit_pose, geometry['top']['sample_center_xyz_m'])
            normal = wrap(fit_pose[2]+geometry['front']['inward_yaw_rad'])
            self.targets.clear()
            self.lock_receipts.clear()
            self.target_confidence.clear()
            self.vision_floor_ns = self.sim+RGBD_PAIR_SLOP_NS
            locked = self.wait_local_lock(proof, anchor, timeout=1.5, extra_guard=held)
            stamp, present = held()
            require(locked[2]['rgb_ns'] > self.vision_floor_ns and
                    dist(locked[0], center) <= .040 and dist(present[:2], fit_pose[:2]) <= .008
                    and abs(wrap(present[2]-fit_pose[2])) <= .030,
                    'predock_face_pose_disagrees')
            latest = self.local_moving_join(anchor, locked[2]['rgb_ns'])
            require(latest and latest[0] == locked[2]['rgb_ns'], 'predock_optical_not_current')
            start = present[:2]
            n = (cos(normal), sin(normal))
            end = tuple(c-PREDOCK_STANDOFF*d for c, d in zip(center, n))
            require(sum((c-s)*d for c, s, d in zip(center, start, n)) > .45,
                    'predock_not_on_observed_front_side')
            bearing = atan2(end[1]-start[1], end[0]-start[0])
            if abs(wrap(bearing-normal)) <= .12:
                points = (start, end)
                goals = ((end, normal),)
            else:
                elbow = tuple(p-PREDOCK_FINAL_LEG*d for p, d in zip(end, n))
                points = (start, elbow, end)
                goals = ((elbow, atan2(elbow[1]-start[1], elbow[0]-start[0])), (end, normal))
            require(.020 < sum(dist(a, b) for a, b in zip(points, points[1:])) < PREDOCK_MAX_PATH,
                    'predock_outside_short_scope')
            self.record('predock_candidate', initial_rgb_ns=face['rgb_ns'], fresh_rgb_ns=locked[2]['rgb_ns'],
                        descriptor_sha256=face['descriptor_sha256'], raster_sha256=face['raster_sha256'],
                        start=present, center_nominal=center, goal=(end[0], end[1], normal), legs=goals,
                        modeled_minimum_m=RESERVE, extra_design_cushion_m=PREDOCK_CUSHION,
                        absolute_error_certified=False)
            original_routes = [self.predock_clear_leg(a, g, ang)
                               for a, (g, ang) in zip(points, goals)]
        finally:
            self.local_phase = None
            self.local_recovering = False

        deadline = self.predock_deadline = monotonic() + PREDOCK_TIMEOUT_S
        retried = False
        planned_distance = 0.
        for i, (destination, heading) in enumerate(goals):
            stamp, measured = self.wait_predock_held_scan(proof, reference)
            # Re-audit the actual start against the frozen same-waypoint tube;
            # an optical absence while facing the tangent is never renewal.
            require(dist(measured[:2], original_routes[i].start) <= .015, 'predock_segment_start_changed')
            route = self.predock_clear_leg(measured[:2], destination, heading)
            planned_distance += dist(*route.path)
            require(planned_distance+sum(dist(*leg.path) for leg in original_routes[i+1:]) < PREDOCK_MAX_PATH,
                    'predock_outside_short_scope')
            if i == 0:
                latest = self.local_moving_join(anchor, locked[2]['rgb_ns'])
                require(latest and latest[0] == locked[2]['rgb_ns'], 'predock_optical_not_current')
                self.predock_first_optic = (tuple(anchor), latest[0], proof['confirmed_ns'], proof['confirmed_rx_ns'])
                self.predock_meter = dict(pose_stamp=stamp, pose_rx=self.pair[1], pose_xy=measured[:2],
                                          wheel=self.local_wheel_sample(), pose_m=0., wheel_m=0.)
            self.record('predock_leg_admitted', leg=i+1, stamp=stamp, start=measured, path=route.path,
                        goal_yaw=heading, modeled_clearance_m=route.static_min,
                        clearance_required_m=RESERVE+PREDOCK_CUSHION, stop=proof,
                        deadline_rx_ns=int(deadline*1_000_000_000),
                        raw_scan_stamp_ns=self.predock_scan[0], raw_scan_rx_ns=self.predock_scan[1],
                        raw_scan_nearest_m=self.predock_scan[2], **self.predock_travel_evidence())
            self.predock_transit = True
            self.camera_holding = False
            try:
                proof, stamp, reached, retried = self.follow_stock_route(
                    route, stamp, deadline, predock=True, retried=retried)
            except BaseException:
                self.write()
                raise
            finally:
                self.camera_holding = True
                self.predock_transit = False
            require(self.predock_first_written, 'predock_motion_not_issued')
            reference = reached
            self.record('predock_leg_stopped', leg=i+1, stop=proof, pose=reached, pose_stamp_ns=stamp,
                        pose_rx_ns=self.local_fixes[stamp][1], **self.predock_travel_evidence())

        self.summary.update(predock_observation_reached=True, predock_measured_pose=reference,
                            predock_planned_distance_m=planned_distance, predock_stop=proof,
                            predock_travel=self.predock_travel_evidence())
        self.targets.clear()
        self.lock_receipts.clear()
        self.target_confidence.clear()
        self.vision_floor_ns = self.sim+RGBD_PAIR_SLOP_NS
        self.local_phase = 'face'
        self.local_recovering = True
        try:
            final = self.wait_local_lock(proof, anchor, timeout=2., extra_guard=held)
            self.wait_predock_held_scan(proof, reference)
            latest = self.local_moving_join(anchor, final[2]['rgb_ns'])
            observed_range = hypot(*final[3][:2])
            require(latest and latest[0] == final[2]['rgb_ns']
                    and abs(observed_range-PREDOCK_STANDOFF) <= .080
                    and abs(atan2(final[3][1], final[3][0])) <= .100, 'predock_final_optical_mismatch')
            self.record('predock_observation_proved', pose=reference, stop=proof, rgb_ns=final[2]['rgb_ns'],
                        measured_target_range_m=observed_range, perpendicular_verified=False,
                        **self.predock_travel_evidence())
            self.summary.update(predock_target_reconfirmed=True,
                                predock_measured_target_range_m=observed_range,
                                predock_travel=self.predock_travel_evidence())
        finally:
            self.local_phase = None
            self.local_recovering = False

    def target_event(self, msg):
        if not self.summary['navigation'] or 'detector' not in self.children:
            return
        stamp = ns(msg.header.stamp)
        p = (msg.position.x, msg.position.y, msg.position.z)
        if self.rack_search and self.rack_advance is not None:
            self.rack_advance_ingress(
                stamp, self.target_watermark, 'target',
                msg.state == Target.NO_TARGET and msg.reason == 'class absent' and
                msg.target_class == self.target_class and msg.header.frame_id == 'base_footprint' and
                p == (0., 0., 0.) and msg.confidence == 0.)
        if self.local_opt:
            if stamp <= self.target_watermark and (self.summary.get('visual_lock') or self.rack_search):
                self.targets.clear()
                self.record('local_target_rejected', stamp=stamp, why='repeated_stamp')
                rack_held = self.rack_search and (self.camera_holding or self.rack_advance is not None)
                require(self.local_phase is None and not (rack_held and self.vision_floor_ns is not None
                                                         and stamp > self.vision_floor_ns),
                        'replayed_local_target')
                return
            self.target_watermark = max(self.target_watermark, stamp)
        if self.rack_search:
            self.rack_targets[stamp] = (monotonic_ns(), msg.state, msg.reason, msg.target_class,
                                        msg.header.frame_id, p, float(msg.confidence))
            if len(self.rack_targets) > 8:
                del self.rack_targets[min(self.rack_targets)]
        self.record('target', stamp=stamp, state=msg.state, label=msg.target_class,
                    position=p, confidence=float(msg.confidence), reason=msg.reason)
        if (self.rack_search and self.vision_floor_ns is not None and stamp > self.vision_floor_ns
                and (self.camera_holding or self.rack_advance is not None)):
            if (msg.state == Target.NO_TARGET and msg.reason == 'stale inference'
                    and self.camera_holding and self.rack_advance is None):
                self.targets.clear()
                return
            require(msg.state == Target.VALID or
                    (msg.state == Target.NO_TARGET and msg.reason == 'class absent'),
                    'rack_optical_fault_or_partial')
        if self.local_recovering:
            require(msg.state == Target.VALID and msg.target_class == self.target_class and
                    msg.header.frame_id == 'base_footprint' and all(map(isfinite, p)) and
                    self.threshold <= msg.confidence <= 1 and .4 < p[0] < 1.2 and
                    abs(p[1]) < .35 and .17 < p[2] < .23,
                    'local_' + self.local_phase + '_recovery_target_invalid')
        min_conf = .07 if self.docking is not None else self.threshold
        if (msg.state != Target.VALID or msg.target_class != self.target_class or
                msg.header.frame_id != 'base_footprint' or not all(map(isfinite, p)) or
                not min_conf <= msg.confidence <= 1 or not .4 < p[0] < 1.2 or
                not abs(p[1]) < .35 or not .17 < p[2] < .23 or
                not fresh(self.sim, stamp, 250) or self.vision_floor_ns is None or
                stamp <= self.vision_floor_ns):
            self.targets.clear()
            return
        if self.targets:
            prev, point, rx = self.targets[-1]
            if (not 0 < stamp-prev < 250*MS or monotonic_ns()-rx >= 250*MS or
                    dist(point, p) > .04):
                self.targets.clear()
        self.targets.append((stamp, p, monotonic_ns()))
        del self.targets[:-3]
        if self.local_opt:
            self.target_confidence[stamp] = float(msg.confidence)
            if len(self.target_confidence) > 8:
                del self.target_confidence[min(self.target_confidence)]

    def rack_row(self, proof):
        # A signed detector row and its actual Target callback must agree,
        # including the empty reason, and join a fresh same-stamp P11 pair.
        stamp = self.lock_watermark
        if not self.vision_floor_ns or stamp <= self.vision_floor_ns or stamp not in self.lock_receipts:
            return None
        require(self.stationary_face_camera_ready() and self.detector_ready(), 'rack_optical_source_lost')
        saved = self.lock_receipts[stamp]
        require(saved is not None, 'rack_replayed_optical_source')
        row, witness_rx = saved
        state = row['target_state']
        empty = (state == Target.NO_TARGET and (
                 self.multi_bay or (row['raw_same_class_count'] == 0
                                    and row['effective_same_class_count'] == 0)))
        require(empty or self.local_optical_unique(row), 'rack_optical_fault_or_ambiguous')
        other, fix = self.rack_targets.get(stamp), self.local_fixes.get(stamp)
        if self.target_watermark != stamp or not other or not fix or stamp > self.sim:
            return None
        target_rx, target_state, reason, label, frame, point, confidence = other
        expected_reason = 'class absent' if empty else ''
        min_conf = .07 if self.docking is not None else self.threshold
        require(target_state == state and reason == expected_reason and label == self.target_class
                and frame == 'base_footprint' and dist(point, row['position_m']) <= 1e-9
                and abs(confidence-row['confidence']) <= 1e-7 and
                ((point == (0., 0., 0.) and confidence == 0.) if empty else
                 (min_conf <= confidence <= 1 and .4 < point[0] < 1.2
                  and abs(point[1]) < .35 and .17 < point[2] < .23)),
                'rack_target_receipt_disagrees')
        paired_rx = row['paired_rx_ns']
        now = monotonic_ns()
        require(stamp > proof['confirmed_ns'] and stamp == row['rgb_ns'] == row['depth_ns'] == row['calibration_info_ns']
                and proof['confirmed_rx_ns'] < paired_rx <= min(target_rx, witness_rx)
                and fix[1] > proof['confirmed_rx_ns'] and fix[3] > LOCAL_LIDAR_MIN,
                'rack_poststop_optical_unbound')
        if not (fresh(self.sim, stamp, 250) and all(fresh(now,t,250) for t in (paired_rx,witness_rx,target_rx,fix[1]))):
            return None
        return dict(rgb_ns=stamp, depth_ns=row['depth_ns'], info_ns=row['calibration_info_ns'],
                    paired_rx_ns=paired_rx, target_rx_ns=target_rx, witness_rx_ns=witness_rx,
                    pose_rx_ns=fix[1], pose=fix[2], nearest_m=fix[3], target_state=state,
                    target_class=label, reason=reason, point=point, confidence=confidence,
                    raw_same_class_count=row['raw_same_class_count'],
                    effective_same_class_count=row['effective_same_class_count'])

    def rack_view_held(self, view, proof, *, advancing=False):
        stamp, pose, rates = self.guard()
        out_ns, out_rx, limited = self.feedback_at_clock('output')
        require((advancing or (self.camera_holding and self.zero
                                and self.zero['limited_ns'] == proof['limited_ns']))
                and self.still and self.still[0] == proof['first_still_ns']
                and self.still[-1] >= proof['confirmed_ns']
                and out_ns >= proof['limited_ns'] and out_rx >= proof['limited_rx_ns']
                and sum(map(abs, limited)) < 1e-8 and max(map(abs, rates)) <= .12
                and dist(pose[:2],view[:2]) <= .015 and abs(wrap(pose[2]-view[2])) <= .050
                and self.local_fixes[stamp][3] > LOCAL_LIDAR_MIN, 'rack_hold_lost')
        if not advancing and monotonic_ns()-self.last_write > 50*MS:
            self.write()

    def rack_collect(self, proof, rows):
        row = self.rack_row(proof)
        if row is None:
            return False
        if not rows or row['rgb_ns'] > rows[-1]['rgb_ns']:
            if rows:
                previous = rows[-1]
                require(previous['target_state'] == row['target_state'], 'rack_mixed_evidence')
                require(all(row[k] > previous[k] for k in ('paired_rx_ns','target_rx_ns','witness_rx_ns','pose_rx_ns')),
                        'rack_nonmonotonic_receipts')
                if row['rgb_ns']-previous['rgb_ns'] >= 250*MS or row['paired_rx_ns']-previous['paired_rx_ns'] >= 250*MS:
                    rows.clear()  # A delayed frame cannot finish the older three-frame vote.
            rows.append(row)
            del rows[:-3]
        if len(rows) != 3 or rows[-1]['rgb_ns']-rows[0]['rgb_ns'] < 120*MS:
            return False
        if rows[-1]['target_state'] == Target.VALID:
            mapped = [self.local_map_point(r['pose'],r['point']) for r in rows]
            require(all(dist(p,mapped[-1]) <= .025 for p in mapped), 'rack_target_identity_conflict')
        return True

    def rack_advance_ingress(self, stamp, watermark, stream, empty):
        # A more recent positive/uncertain observation cannot be erased by a
        # later empty. Do not wait for its other half to veto the pending turn.
        if stamp <= self.vision_floor_ns:
            return
        last_empty = self.rack_advance[2]
        if not (stamp > max(watermark, last_empty) and empty):
            if self.rack_advance_veto is None:
                self.rack_advance_veto = stamp
                self.record('rack_alternate_optical_veto', stamp=stamp, stream=stream,
                            empty_stamp=last_empty, previous_watermark=watermark)
            raise ValueError('rack_alternate_optical_veto')

    def rack_alternate_source(self):
        require(self.rack_advance_veto is None, 'rack_alternate_optical_veto')
        proof, view, last_empty = self.rack_advance
        self.rack_view_held(view,proof,advancing=True)
        row = self.rack_row(proof)
        require(row and row['rgb_ns'] >= last_empty and row['target_state'] == Target.NO_TARGET
                and row['reason'] == 'class absent', 'rack_alternate_not_authorized')
        return row

    @staticmethod
    def apron_contains(pose):
        lo, hi, half_width = CAL_APRON
        return lo <= pose[0] <= hi and abs(pose[1]) <= half_width and abs(pose[2]) <= .140

    def apron_pulse(self, label, v, w, duration_ms, stop):
        stamp, origin, rates = self.guard()
        require(self.zero and self.zero['limited_ns'] == stop['limited_ns'] and self.still
                and self.still[0] == stop['first_still_ns'] and self.still[-1] >= stop['confirmed_ns']
                and stamp > stop['confirmed_ns'] and self.pair[1] > stop['confirmed_rx_ns']
                and not self.pending and max(map(abs, rates)) <= .12
                and self.recent('output', monotonic_ns()) == (0., 0.)
                and self.apron_contains(origin), 'apron_start_not_measured_held')
        wheel0 = self.local_wheel_sample()
        require(wheel0[0] >= stop['confirmed_ns'] and wheel0[1] >= stop['confirmed_rx_ns'],
                'apron_wheel_origin_not_held')
        seconds = duration_ms*.001
        model = [calibration_center(origin,v,w,(seconds+.5)*i/16) for i in range(17)]
        clearance = swept_clearance(self.grid, tuple(q[:2] for q in model))
        require(all(self.apron_contains(q) for q in model) and clearance > RESERVE, 'apron_sweep')
        stroke_cap = v*(seconds+.5)+.001
        yaw_cap = abs(w)*(seconds+.5)+.010
        start_sim = self.sim
        end_sim = start_sim+duration_ms*MS
        deadline = monotonic_ns()+(duration_ms+200)*MS

        def current():
            st, pose, _ = self.guard()
            elapsed = min(seconds, max(0., (st-start_sim)*1e-9))
            expected = calibration_center(origin,v,w,elapsed)
            wheel = self.local_wheel_sample()
            distance, turn = self.local_wheel_delta(wheel0[2],wheel[2])
            require(self.apron_contains(pose) and dist(pose[:2], expected[:2]) <= TRACK_LIMIT
                    and abs(wrap(pose[2]-expected[2])) <= .055, 'apron_pose_bound')
            require(-.001 <= distance <= stroke_cap and abs(turn) <= yaw_cap and turn*w >= -.0004,
                    'apron_wheel_bound')
            limited = self.recent('output',monotonic_ns())
            require(limited == (0.,0.) or max(abs(limited[0]-v),abs(limited[1]-w)) < 1e-8,
                    'apron_noncanonical_output')
            return st, pose, wheel, distance, turn

        def moving():
            nonlocal stamp
            if self.sim >= end_sim:
                self.begin_stop()
                return True
            require(monotonic_ns() < deadline and monotonic_ns()-self.last_write < 200*MS,
                    'apron_renewal_timeout')
            st, _, _, _, _ = current()
            if self.pending is not None or st == stamp:
                return False
            require(0 < st-stamp < 250*MS and self.exclusive(), 'apron_renewal_or_owner')
            require(monotonic_ns() < deadline and monotonic_ns()-self.last_write < 200*MS
                    and self.sim < end_sim, 'apron_renewal_timeout')
            if self.passive_odom:
                self.write(v,w,passive_deadline=min(deadline,self.last_write+200*MS))
            else:
                self.write(v,w)
            stamp = st
            return False

        require(self.exclusive() and current()[0] == stamp and monotonic_ns() < deadline
                and self.sim == start_sim, 'apron_admission_lost')
        self.zero = None
        if self.passive_odom:
            self.write(v,w,passive_deadline=deadline)
        else:
            self.write(v,w)
        self.record('apron_pulse_started', label=label, v=v, w=w, duration_ms=duration_ms,
                    stamp=stamp, origin=origin, wheel=wheel0, stop=stop, start_sim_ns=start_sim,
                    command_rx_ns=self.last_write, end_sim_ns=end_sim, static_min_m=clearance,
                    stroke_cap_m=stroke_cap, yaw_cap_rad=yaw_cap)
        self.wait_for(moving, (deadline-monotonic_ns())*1e-9, 'apron_pulse_timeout')
        proof = self.stop(timeout=2., renewing=True)
        self.wait_for(lambda: self.pending is None and self.pair[0] > proof['confirmed_ns']
                      and self.pair[1] > proof['confirmed_rx_ns'], 1., 'apron_no_poststop_pose')
        st, pose, wheel, distance, turn = current()
        require(wheel[0] >= proof['confirmed_ns'] and wheel[1] >= proof['confirmed_rx_ns']
                and distance >= .012 and (abs(turn) <= .010 if not w else .040 <= turn*(1 if w>0 else -1)),
                'apron_stroke_not_measured')
        self.record('apron_pulse_stopped', label=label, stamp=st, pose=pose, wheel=wheel,
                    wheel_travel_m=distance, wheel_yaw_rad=turn, stop=proof)
        return proof

    def passive_route_stop(self, label, proof, *, event='passive_odom_apron_stop'):
        if not self.passive_odom:
            return
        self.guard()
        evidence = self.passive_current(require_amcl=True)
        require(evidence is not None and self.passive_fresh(evidence,monotonic_ns()) and
                evidence[0]['stamp_ns'] > proof['confirmed_ns'] and
                min(evidence[0]['joint_rx_ns'],evidence[2][1],evidence[3][1]) >
                proof['confirmed_rx_ns'] and self.pair[0] > proof['confirmed_ns'],
                'passive_odom_unproved_after_route_stop')
        self.record(event, label=label, stop=proof,
                    p11_stamp_ns=self.pair[0], p11_rx_ns=self.pair[1], p11_pose=self.pair[2],
                    **self.passive_evidence(evidence))

    def calibrate_apron(self):
        scope = ('passive_odom_stock_apron_only' if self.passive_odom else 'stock_apron_calibration_only')
        self.summary.update(scope=scope, calibration_motion=False,
                            calibration_validated=False)
        stamp, pose, _ = self.guard()
        goal = (-.28,0.,0.)
        lo, hi, half_width = CAL_APRON
        # All-yaw stock chassis and wheel sweep along the neutral apron
        # centreline, debited the full lateral width by the distance bound.
        lane = swept_clearance(self.grid, ((lo,0.),(hi,0.)))-half_width
        plan = self.grid.plan(pose[:2],goal[:2])
        if self.passive_amcl_omni:
            require(abs(pose[0]+.400) <= .003 and abs(pose[1]) <= .002
                    and abs(wrap(pose[2])) <= .006, 'apron_front_not_neutral_start')
            clearance_tube = apron_front_clearance(self.grid)
            require(clearance_tube > RESERVE, 'apron_front_insufficient_tube')
            path = ((pose[0],0.),goal[:2])
            route_type = ApronFrontRoute
            self.summary['apron_front_reference'] = True
            self.record('apron_front_reference', stamp=stamp, start=pose, clearance_tube_m=clearance_tube,
                        start_x_bound_m=.003, start_cross_bound_m=.002, start_yaw_bound_rad=.006)
        else:
            path, route_type = (pose[:2],goal[:2]), Route
        clearance = swept_clearance(self.grid,path)
        require(dist(pose[:2],(-.4,0.)) <= .025 and plan['status'] == 'ok'
                and clearance > RESERVE and lane > RESERVE, 'apron_entrance_sweep')
        route = route_type(path[0],goal[:2],goal[2],clearance,tuple(plan['path']),path)
        self.record('apron_calibration_route', stamp=stamp, start=pose, goal=goal, executed=path,
                    static_min_m=clearance, lane_static_min_m=lane)
        try:
            proof, stop_stamp, stop_pose, _ = self.follow_stock_route(route, stamp, monotonic()+25.)
            if self.passive_amcl_omni:
                require(stop_stamp > proof['confirmed_ns'] and abs(wrap(stop_pose[2])) <= ALIGN_YAW,
                        'apron_front_stop_yaw_unqualified')
            self.passive_route_stop('entry',proof)
            for label,v,w,ms in (('straight',.020,0.,800),('left',.015,.050,1000),
                                 ('right',.015,-.050,1000)):
                proof = self.apron_pulse(label,v,w,ms,proof)
                self.passive_route_stop(label,proof)
        except BaseException:
            if self.passive_odom and self.passive_motion is not None:
                self.passive_veto = True
            self.write()
            raise
        self.summary.update(calibration_motion=True, calibration_stop=proof)

    def search_rack(self):
        scope = 'stock_front_rack_first_view' if self.front_rack else 'stock_rack_search'
        self.summary.update(scope=scope, rack_target_found=False, rack_search_complete=False,
                            absolute_perpendicular_verified=False, pickup_authorized=False,
                            mission_start_sim_ns=self.sim)
        cfg = config()
        views = rack_viewpoints(cfg)
        if self.front_rack:
            from m1_front_rack_advisory import FrontRackAdvisory, propose_first_rack

            self.summary.update(rack_first_view_observed=False, rack_alternate_authorized=False)
            # The left approach has stronger predicted orthogonal wall
            # support (19 vs 13 columns). Ordering is independent of class.
            left = self.local_mode in ('search','dock','pick','deliver','deliver_all')
            views = views[1:] if left else views[:1]
        prior = previous_view = empty = None
        retried = False
        for i, view in enumerate(views):
            stamp, pose, _ = self.guard()
            front_guide = None
            if self.front_rack:
                proposed = propose_first_rack(self.grid, cfg, pose, left=left)
                if self.wall_tracking:
                    from m1_rack_route_search import _alternative
                    # Fixed winner of the stock 12-way offline search. Recheck
                    # its full sweep starting at this run's measured pose.
                    bend = (.260, 1.10) if left else (.290, 1.16)
                    proposed = _alternative(self.grid, proposed, *bend)
                    require(proposed is not None, 'unqualified_first_bend')
                    self.summary.update(wall_guidance=True)
                require(i == 0 and proposed.view == view, 'front_rack_station_out_of_scope')
                front_guide = FrontRackAdvisory(proposed)
                route = front_guide.center
                self.record('rack_front_plan', station=1, stamp=stamp, start=pose, goal=view,
                            front=proposed.front, middle=proposed.middle, length_m=proposed.length_m,
                            turn_clearance_m=proposed.turn_clearance_m,
                            static_min_m=proposed.whole_clearance_m)
            else:
                route = rack_route(self.grid,pose[:2],view,alternate=bool(i))
            self.rack_deadline = monotonic()+(105. if i else 120.)
            if i:
                require(prior and previous_view and empty and len(empty) == 3, 'rack_alternate_without_empty')
                self.rack_view_held(previous_view,prior)
                self.rack_advance = (prior,previous_view,empty[-1]['rgb_ns'])
            self.record('rack_route', station=i+1, stamp=stamp, start=pose, goal=view,
                        p12_reachability=route.grid_points, executed=route.path,
                        static_min_m=route.static_min, deadline_rx_ns=int(self.rack_deadline*1_000_000_000))
            self.camera_holding = False
            try:
                proof,stamp,pose,retried = self.follow_stock_route(
                    route, stamp,self.rack_deadline,retried=retried,
                    rack_floor=None if self.front_rack else (RACK_TAIL_RESERVE if i else RESERVE),
                    front_guide=front_guide)
            except BaseException:
                if self.front_rack and self.passive_motion is not None:
                    self.passive_veto = True
                self.write()
                raise
            finally:
                self.camera_holding = True
                self.rack_deadline = None
            require(self.rack_advance is None, 'rack_alternate_never_authorized')
            if self.front_rack:
                require(abs(wrap(pose[2]-view[2])) <= ALIGN_YAW, 'front_rack_stop_yaw_unqualified')
                self.passive_route_stop('first_view',proof,event='passive_odom_rack_stop')
            self.summary.update(navigation=True,view_pose=pose,view_stamp=stamp,stop=proof)
            self.record('rack_view_reached', station=i+1, pose=pose, stamp=stamp, stop=proof)
            rows = []
            if not i:
                proof = self.observe(view,rack_rows=rows)
            else:
                self.vision_floor_ns = self.sim+RGBD_PAIR_SLOP_NS

                def ready():
                    self.rack_view_held(view,proof)
                    return self.rack_collect(proof,rows)

                self.wait_for(ready,4.,'rack_no_fresh_exact_optical_evidence')
            self.rack_view_held(view,proof)
            latest = self.rack_row(proof)
            require(latest and latest['rgb_ns'] == rows[-1]['rgb_ns'], 'rack_latest_optical_unbound')
            found = latest['target_state'] == Target.VALID
            self.record('rack_view_evidence',station=i+1, stop=proof,
                        state='found' if found else 'class_absent', frames=rows)
            if self.front_rack:
                if self.local_mode == 'deliver_all':
                    self._deliver_all_front_row(cfg, view, proof, rows, latest, found)
                    return
                views_checked = 1
                current_view = view
                if not found and self.local_mode in ('search', 'dock', 'pick', 'deliver'):
                    for next_y in (-.50, 1.40, -1.50):
                        self.stop_camera_bridge()
                        transit = self.transit_type(self, cfg, next_y)
                        self.transport = transit
                        try:
                            proof = transit.run()
                        finally:
                            self.transport = None
                        stamp, pose, _ = self.guard()
                        current_view = (.58, next_y, 0.)
                        self.summary.update(view_pose=pose, view_stamp=stamp, stop=proof)
                        self.record('rack_view_reached', station=views_checked+1,
                                    pose=pose, stamp=stamp, stop=proof)
                        rows = []
                        proof = self.observe(current_view, rack_rows=rows)
                        self.rack_view_held(current_view, proof)
                        latest = self.rack_row(proof)
                        require(latest and latest['rgb_ns'] == rows[-1]['rgb_ns'],
                                'rack_latest_optical_unbound')
                        found = latest['target_state'] == Target.VALID
                        views_checked += 1
                        self.record('rack_view_evidence', station=views_checked, stop=proof,
                                    state='found' if found else 'class_absent', frames=rows)
                        if found:
                            if abs(next_y - 1.40) < .01:
                                self.stop_camera_bridge()
                                align_transit = self.transit_type(self, cfg, 1.50)
                                self.transport = align_transit
                                try:
                                    proof = align_transit.run()
                                finally:
                                    self.transport = None
                                stamp, pose, _ = self.guard()
                                current_view = (.58, 1.50, 0.)
                                self.summary.update(view_pose=pose, view_stamp=stamp, stop=proof)
                                rows = []
                                proof = self.observe(current_view, rack_rows=rows)
                                self.rack_view_held(current_view, proof)
                                latest = self.rack_row(proof)
                                require(latest and latest['rgb_ns'] == rows[-1]['rgb_ns']
                                        and latest['target_state'] == Target.VALID,
                                        'rack_outer_align_lock_lost')
                            break
                self.summary.update(rack_first_view_observed=True, rack_views_checked=views_checked,
                                    rack_first_view_result='found' if found else 'class_absent',
                                    rack_target_found=found, visual_lock=found,
                                    rack_search_complete=True)
                if found:
                    self.summary['rack_tool_planar_range_m'] = hypot(*latest['point'][:2])
                    if self.local_mode in ('dock', 'pick', 'deliver', 'deliver_all'):
                        from m1_rack_dock import Dock
                        dock_sim_ns = self.sim
                        self.docking = Dock(self, current_view, rows)
                        self.rack_deadline = self.docking.deadline
                        try:
                            dock_stop = self.docking.run(proof)
                            if self.local_mode in ('pick', 'deliver'):
                                from m1_rack_pick import pick
                                pick(self, dock_stop)
                        finally:
                            self.write()
                            self.rack_deadline = self.docking = None
                        if self.local_mode == 'deliver':
                            carry_sim_ns = self.sim
                            self.transport = self.transport_type(self, cfg)
                            self.transport.run()
                            item = dict(index=0, category=self.target_class, release_sim_ns=self.sim,
                                        **self.transport.item_timing(
                                            dock_sim_ns-self.summary['mission_start_sim_ns'],
                                            carry_sim_ns-dock_sim_ns))
                            self.summary['item_records'] = [item]
                            self.record('item_phase_timing', **item)
                return
            if found:
                self.summary.update(visual_lock=True, rack_target_found=True,rack_search_complete=True,
                                    rack_views_checked=i+1,rack_tool_planar_range_m=hypot(*latest['point'][:2]))
                return
            self.summary['rack_views_checked'] = i+1
            prior, previous_view, empty = proof, view, tuple(rows)
        self.summary['rack_search_complete'] = True

    def _deliver_all_front_row(self, cfg, first_view, first_proof, first_rows, first_latest, first_found):
        """Continuous multi-item delivery inside a single Gazebo simulation."""
        from m1_rack_dock import Dock
        from m1_rack_pick import pick

        raw_queue = os.getenv('M1_TARGET_CLASSES', 'tool,instrument,food,medicine')
        queue = [c.strip() for c in raw_queue.split(',') if c.strip()]
        valid = ('food', 'tool', 'instrument', 'medicine')
        require(queue and all(c in valid for c in queue) and len(set(queue)) == len(queue),
                'invalid_multi_delivery_queue')
        require(queue[0] == self.target_class, 'multi_queue_first_class_mismatch')
        # Record behavior-tree start sim time from the initial rack_route event
        mission_start_sim_ns = self.summary.get('mission_start_sim_ns') or self.sim
        self.record('mission_multi_start', queue=queue, mission_start_sim_ns=mission_start_sim_ns)

        placed = []
        remaining_bays = [0.50, -0.50, 1.50, -1.50]
        current_view = first_view
        proof = first_proof
        rows = first_rows
        latest = first_latest
        found = first_found
        item_records = []
        self.summary['item_records'] = item_records

        for idx, category in enumerate(queue):
            search_sim_ns = self.sim if idx else mission_start_sim_ns
            if idx > 0:
                self.set_detector_class(category)
                self.parked_arm.reset_for_next(category)
                self.arm_task = None
                self.summary.update(
                    target_class=category,
                    docked=False,
                    pickup_authorized=False,
                    lift_confirmed=False,
                    visual_lock=False,
                    released_pending_audit=False,
                )
                stamp, pose, _ = self.guard()
                self.parked_gap = None
                self.summary.update(view_pose=pose, view_stamp=stamp, stop=proof)
                rows = []
                proof = self.observe(current_view, rack_rows=rows)
                self.rack_view_held(current_view, proof)
                latest = self.rack_row(proof)
                require(latest and latest['rgb_ns'] == rows[-1]['rgb_ns'],
                        'rack_latest_optical_unbound')
                found = latest['target_state'] == Target.VALID
                self.record('rack_view_evidence', station=idx+1, category=category, stop=proof,
                            state='found' if found else 'class_absent', frames=rows)

            if not found:
                candidates = [y for y in remaining_bays if abs(y - current_view[1]) > .05]
                for next_y in candidates:
                    obs_y = 1.40 if abs(next_y - 1.50) < .01 else next_y
                    self.stop_camera_bridge()
                    transit = self.transit_type(self, cfg, obs_y, placed=tuple(placed))
                    self.transport = transit
                    try:
                        proof = transit.run()
                    finally:
                        self.transport = None
                    stamp, pose, _ = self.guard()
                    current_view = (.58, obs_y, 0.)
                    self.summary.update(view_pose=pose, view_stamp=stamp, stop=proof)
                    rows = []
                    proof = self.observe(current_view, rack_rows=rows)
                    self.rack_view_held(current_view, proof)
                    latest = self.rack_row(proof)
                    require(latest and latest['rgb_ns'] == rows[-1]['rgb_ns'],
                            'rack_latest_optical_unbound')
                    found = latest['target_state'] == Target.VALID
                    self.record('rack_view_evidence', station=idx+1, category=category, stop=proof,
                                state='found' if found else 'class_absent', frames=rows)
                    if found:
                        if abs(obs_y - 1.40) < .01:
                            self.stop_camera_bridge()
                            align_transit = self.transit_type(self, cfg, 1.50, placed=tuple(placed))
                            self.transport = align_transit
                            try:
                                proof = align_transit.run()
                            finally:
                                self.transport = None
                            stamp, pose, _ = self.guard()
                            current_view = (.58, 1.50, 0.)
                            self.summary.update(view_pose=pose, view_stamp=stamp, stop=proof)
                            rows = []
                            proof = self.observe(current_view, rack_rows=rows)
                            self.rack_view_held(current_view, proof)
                            latest = self.rack_row(proof)
                            require(latest and latest['rgb_ns'] == rows[-1]['rgb_ns']
                                    and latest['target_state'] == Target.VALID,
                                    'rack_outer_align_lock_lost')
                        break

            require(found, f'multi_item_not_found:{category}')
            self.summary.update(rack_first_view_observed=True, rack_target_found=True,
                                visual_lock=True, rack_search_complete=True,
                                rack_tool_planar_range_m=hypot(*latest['point'][:2]))

            # Dock, pick, and carry with bounded safety
            dock_sim_ns = self.sim
            self.docking = Dock(self, current_view, rows)
            self.rack_deadline = self.docking.deadline
            try:
                dock_stop = self.docking.run(proof)
                pick(self, dock_stop)
            finally:
                self.write()
                self.rack_deadline = self.docking = None

            carry_sim_ns = self.sim
            self.transport = self.transport_type(self, cfg, placed=tuple(placed))
            try:
                self.transport.run()
                placed.append(category)
                picked_bay = min(remaining_bays, key=lambda y: abs(y - current_view[1]))
                remaining_bays.remove(picked_bay)
                release_sim_ns = self.sim
                item = dict(index=idx, category=category, bay_y=picked_bay, release_sim_ns=release_sim_ns,
                            **self.transport.item_timing(dock_sim_ns-search_sim_ns,
                                                         carry_sim_ns-dock_sim_ns))
                item_records.append(item)
                self.record('item_delivered', index=idx, category=category,
                            bay_y=picked_bay, placed=list(placed))

                if idx + 1 < len(queue):
                    phase = item['phase_sim_ns']
                    phase.update(withdrawal=None)
                    phase['return'] = None
                    # 0. Stow arm from APPROACH to STOW while parked at east zone
                    # Keep self.transport set so LiveWall continues using transport_wall.
                    arm = self.arm_task
                    arm.start_stow()

                    def arm_stowed():
                        if monotonic_ns() - self.last_write >= 50*MS:
                            self.write()
                        st = arm.tick()
                        require(st != 'fault', 'stow_fault:' + str(arm.fault_reason))
                        return st == 'stowed' and self.sealed is False

                    self.wait_for(arm_stowed, 20., 'post_release_stow_timeout', require_pair=False)
                    self.arm_task = None
                    self.wait_for(lambda: self.rack_probe.current(self.pair[0], monotonic_ns()),
                                  5., 'post_stow_wall_fix_timeout', require_pair=False)
                    withdrawal_sim_ns = self.sim
                    phase['place_stow'] += withdrawal_sim_ns-release_sim_ns

                    # 1. Straight stowed withdrawal from placement pose to RETURN_STAGE_X
                    wd = self.withdrawal_type(self, cfg, category)
                    self.transport = wd
                    wd.run()
                    return_sim_ns = self.sim
                    phase['withdrawal'] = return_sim_ns-withdrawal_sim_ns

                    # 2. Forward-only stowed return through rail aperture to next unpicked bay
                    next_bay = remaining_bays[0]
                    ret = self.return_type(self, cfg, category, next_bay, placed=tuple(placed))
                    self.transport = ret
                    proof = ret.run()
                    phase['return'] = self.sim-return_sim_ns
                    item['return_segments'] = ret.timing.rows
                    current_view = (.58, next_bay, 0.)
                else:
                    self.arm_task = None
                self.record('item_phase_timing', **item)
            finally:
                self.transport = None
                self.arm_task = None

        total_sim_s = (item_records[-1]['release_sim_ns'] - mission_start_sim_ns) / 1e9
        self.record('mission_multi_complete', queue=queue, delivered=list(placed),
                    mission_start_sim_ns=mission_start_sim_ns,
                    last_release_sim_ns=item_records[-1]['release_sim_ns'],
                    total_sim_elapsed_s=total_sim_s)
        self.summary.update(
            scope='stock_continuous_four_item_delivery',
            mission_complete=True,
            delivered_categories=list(placed),
            item_records=item_records,
            mission_start_sim_ns=mission_start_sim_ns,
            last_release_sim_ns=item_records[-1]['release_sim_ns'],
            total_sim_elapsed_s=total_sim_s,
            released_pending_audit=True,
        )

    def observe(self, view=VIEW, *, rack_rows=None):
        # No ROS camera bridge before the measured stop. Stock RGB-D
        # can skip rendering during transit without changing its model.
        # The late bridge has no clock, LiDAR or command endpoint.
        require(self.summary['navigation'] and self.zero and self.zero['limited_ns'] and
                self.summary['view_stamp'] > self.summary['stop']['confirmed_ns'],
                'camera_start_without_stop')
        require(not any(self.count_publishers(topic) for topic, _, _ in CAMERA_TOPICS),
                'premature_camera_bridge')
        require(self.detector_ready(), 'prewarmed_detector_lost')

        def require_view(p, rates):
            require(max(map(abs, rates)) <= .12 and dist(p[:2], view[:2]) <= .015 and
                    abs(wrap(p[2]-view[2])) <= .05, 'view_drift')

        def view_held(now=None):
            _, p, rates = self.guard(now=now)
            require_view(p, rates)
            if monotonic_ns() - self.last_write > 50*MS:
                self.write()

        def camera_ready():
            return all(self.endpoint(topic, CAMERA_BRIDGE, typ)
                       for topic, typ, _ in CAMERA_TOPICS)

        view_held()
        self.camera_holding = True
        self.record('camera_bridge_start', after_ns=self.summary['stop']['confirmed_ns'])
        self.start('camera', 'ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
                   *(f'{topic}@{ros_type}[{gz_type}' for topic, ros_type, gz_type in CAMERA_TOPICS),
                   '--ros-args', '-r', '__node:=' + CAMERA_BRIDGE)

        # /clock, wheel feedback and the limiter expire independently when
        # stock RGB-D starts. One gap while parked only suspends observation;
        # expired samples never prove stop or let visual evidence through.
        arrival = self.summary['stop']
        pause = proof = None
        resumed = set()
        qualified = startup_proved = False

        def monitor_camera():
            nonlocal pause, proof, qualified
            if rack_rows is not None and self.parked_gap is not None and pause is None:
                # A discarded wall frame cannot contribute to the three
                # post-stop observations. Keep checking all stop interlocks.
                _, _, rates = self.guard(require_pair=False)
                require(self.camera_holding and self.still and self.zero['limited_ns']
                        and self.passive_motion is None and max(map(abs, rates)) <= .12,
                        'rack_parked_stop_lost')
                rack_rows.clear()
                self.vision_floor_ns = max(self.vision_floor_ns or 0, self.parked_gap)
                if monotonic_ns()-self.last_write >= 50*MS:
                    self.write()
                return
            if startup_proved or qualified:
                view_held()
                return

            self.trace.check()
            now = monotonic_ns()
            feedback = {k: self.feedback_at_clock(k) for k in ('joint', 'output')}
            expired = {k for k, (stamp, rx, _) in feedback.items()
                       if not (fresh(self.sim, stamp, 120) and fresh(now, rx, 120))}
            if not fresh(now, self.clock_rx, 120):
                expired.add('clock')
            if pause is None and not expired:
                view_held(now)
                return

            require(self.sealed is False and self.valid_rx and fresh(now, self.valid_rx, 250)
                    and self.pair, 'camera_hold_health')
            entering = pause is None
            if entering:
                stamp, receipt, pose = self.pair
                jq_stamp, jq_rx, (rates, q, dq) = feedback['joint']
                out_stamp, out_rx, (v, w) = feedback['output']
                # Last previously qualified stop, not a new proof. A changed
                # or missing edge or an observed rebound cannot enter recovery.
                require(self.camera_holding and self.zero and
                        all(self.zero.get(k) == arrival[k] for k in
                            ('command_ns', 'command_rx_ns', 'limited_ns', 'limited_rx_ns')) and
                        self.still and self.still[0] == arrival['first_still_ns'] and
                        self.still[-1] >= arrival['confirmed_ns'] and
                        jq_stamp >= arrival['confirmed_ns'] and jq_rx >= arrival['confirmed_rx_ns'] and
                        out_stamp >= arrival['limited_ns'] and out_rx >= arrival['limited_rx_ns'] and
                        abs(v) + abs(w) < 1e-8 and stowed(q, dq) and
                        stamp > arrival['confirmed_ns'] and receipt > arrival['confirmed_rx_ns'] and
                        fresh(self.sim, stamp, 250) and fresh(now, receipt, 250),
                        'camera_hold_not_previously_proved')
                require_view(pose, rates)
                pause = (now + 1_000*MS, self.sim, self.clock_rx)
                self.targets.clear()
                if self.local_opt:
                    self.lock_receipts.clear()
                    self.target_confidence.clear()
                self.vision_floor_ns = None
                self.begin_stop()
                self.record('camera_clock_hold', clock_ns=pause[1], clock_rx_ns=pause[2],
                            expired=sorted(expired),
                            feedback={k: (t, rx) for k, (t, rx, _) in feedback.items()},
                            zero=dict(self.zero))
            require(now < pause[0], 'camera_clock_recovery_timeout')
            if entering or now - self.checked >= 20*MS:
                require(self.exclusive(), 'camera_hold_controller_or_sensor_conflict')
                self.checked = now
            if now - self.last_write > 50*MS:
                self.write()

            repeat = expired & resumed
            if repeat:
                require(self.local_opt and self.camera_holding and self.local_phase is None and
                        not self.summary['visual_lock'],
                        'camera_clock_repeated_gap' if 'clock' in repeat
                        else 'camera_feedback_repeated_gap')
                # A partial resumption without a newer P11 pair never qualified
                # this parked hold. Discard the incomplete stop, keep the first
                # deadline, and demand new measured proof after explicit zero.
                resumed.clear()
                previous_proof, proof = proof, None
                self.targets.clear()
                self.lock_receipts.clear()
                self.target_confidence.clear()
                self.vision_floor_ns = None
                pause = (pause[0], self.sim, self.clock_rx)
                self.begin_stop()
                self.record('camera_clock_hold_restarted', expired=sorted(expired),
                            clock_ns=pause[1], clock_rx_ns=pause[2], deadline_rx_ns=pause[0],
                            discarded_stop=previous_proof, zero=dict(self.zero))
                return
            if 'clock' not in expired and self.sim > pause[1] and self.clock_rx > pause[2]:
                resumed.add('clock')
            for label, (stamp, rx, _) in feedback.items():
                if label not in expired and stamp > pause[1] and rx > self.zero['command_rx_ns']:
                    resumed.add(label)
            if expired or len(resumed) < 3:
                return

            if proof is None:
                if (len(self.still) < 3 or self.still[-1] - self.still[0] < 120*MS
                        or self.sim < self.still[-1]):
                    return
                proof = self.record_stop()

            stamp, receipt, _ = self.pair
            if (self.pending is not None or stamp <= proof['confirmed_ns'] or
                    receipt <= proof['confirmed_rx_ns']):
                return
            view_held()
            require(monotonic_ns() < pause[0], 'camera_clock_recovery_timeout')
            qualified = True
            # Target carries the RGB stamp. Its paired depth can be 25ms
            # older; require both images to postdate recovery.
            self.vision_floor_ns = self.sim + RGBD_PAIR_SLOP_NS
            self.summary['camera_stop_recovered'] = proof
            self.record('camera_clock_requalified', stamp=stamp, pair_rx_ns=receipt, stop=proof,
                        vision_floor_ns=self.vision_floor_ns)

        self.wait_for(lambda: self.parked_gap is None and (pause is None or qualified) and camera_ready(),
                      10, 'no_post_stop_camera_bridge', camera_monitor=monitor_camera)
        # No RGB-D could reach the prewarmed detector before the measured stop.
        # Qualify only later original frames, preserving any newer recovery floor.
        self.vision_floor_ns = max(self.sim, self.vision_floor_ns or 0)
        self.record('camera_bridge_ready', vision_floor_ns=self.vision_floor_ns)

        def locked():
            nonlocal startup_proved
            if rack_rows is None:
                require(camera_ready(), 'camera_bridge_lost')
            if self.parked_gap is not None or (pause is not None and not qualified):
                return False
            if rack_rows is not None:
                held_stop = proof if proof is not None else arrival
                self.rack_view_held(view, held_stop)
                ready = self.rack_collect(held_stop, rack_rows)
                if rack_rows and not startup_proved:
                    startup_proved = True
                    self.record('vision_startup_proved', stamp=rack_rows[-1]['rgb_ns'])
                return ready
            if (not self.targets or not fresh(self.sim, self.targets[-1][0], 250) or
                    not fresh(monotonic_ns(), self.targets[-1][2], 250) or
                    not self.detector_ready()):
                return False
            if not startup_proved:
                startup_proved = True
                self.record('vision_startup_proved', stamp=self.targets[-1][0])
            if len(self.targets) < 3:
                return False
            view_held()
            return True

        self.wait_for(locked, self.vision_wait_s, 'no_post_stop_visual_lock',
                      camera_monitor=monitor_camera)
        if rack_rows is not None:
            return proof if proof is not None else arrival
        self.summary.update(visual_lock=True, observations=self.targets[-3:])


def main():
    valid_classes = ('food', 'tool', 'instrument', 'medicine')
    if len(sys.argv) != 2 or sys.argv[1] not in valid_classes:
        raise SystemExit('usage: python3 tools/m1.py {food|tool|instrument|medicine}')
    target_class = sys.argv[1]
    require(os.getenv('ROS_AUTOMATIC_DISCOVERY_RANGE') == 'LOCALHOST' and
            os.getenv('GZ_IP') == '127.0.0.1' and os.getenv('GZ_PARTITION') and
            1 <= int(os.getenv('ROS_DOMAIN_ID', '0')) <= 232, 'require_isolated_simulation')
    if os.getenv('M1_OUTPUT'):
        out = Path(os.environ['M1_OUTPUT']).resolve()
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = Path(tempfile.mkdtemp(prefix='m1-tool-'))
    print('M1 output:', out, flush=True)
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    summary = None
    face_seal = None

    def save_summary():
        data = json.dumps(summary, indent=2, allow_nan=False)
        (out / 'summary.json').write_text(data + '\n')
        print(data, flush=True)

    try:
        try:
            with ExitStack() as stack:
                node = Mission(out, stack, target_class=target_class)
                summary = node.summary
                try:
                    if not node.apron_calibration and node.local_mode != 'stationary':
                        node.prewarm_detector()
                    node.boot()
                    if node.local_mode == 'stationary':
                        node.rack_probe.check_stationary()
                    elif node.apron_calibration:
                        node.calibrate_apron()
                    elif node.rack_search:
                        node.search_rack()
                    else:
                        node.navigate()
                        node.observe()
                        if node.face_stage == 'predock':
                            node.observe_predock()
                        elif node.face_stage == 'nav_view':
                            face_seal = node.observe_faces_at_view()
                        else:
                            if node.local_opt:
                                node.align_and_step()
                            if node.face_out is not None:
                                face_seal = node.observe_stationary_faces()
                except BaseException as error:
                    summary.update(failure=type(error).__name__ + ': ' + str(error))
                    raise
                finally:
                    try:
                        if node.sim:
                            node.write()
                    finally:
                        if face_seal is None:
                            save_summary()
                        try:
                            node.executor_loop.shutdown()
                        finally:
                            node.destroy_node()
        finally:
            rclpy.try_shutdown()
        if face_seal is not None:
            # All children, tape, and ROS callbacks are closed before any fit.
            summary.update(fit_sealed_faces(face_seal))
    except BaseException as error:
        if face_seal is not None:
            summary.setdefault('failure', type(error).__name__ + ': ' + str(error))
        raise
    finally:
        if face_seal is not None:
            save_summary()


if __name__ == '__main__':
    main()
