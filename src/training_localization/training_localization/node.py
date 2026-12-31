"""Project sensor data, then admit only recent AMCL fixes with a complete TF chain."""

from base64 import b64encode
from collections import deque
import csv
import json
import math
from pathlib import Path
from queue import Full, Queue
from threading import Thread
import time

from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformException, TransformListener

from .projection import (BINS, INCREMENT, NATIVE_LIDAR_COLUMNS, NATIVE_LIDAR_RINGS,
                         NATIVE_WALL_INCREMENT, RANGE_MIN, RANGE_MAX, check_extrinsics,
                         localization_error, project, xyz_array)


NATIVE_WALL_TRACE_LIMIT = 2_000
LIDAR_CLOCK_LEAD_NS = 20_000_000


def planar(xyz, q):
    values = (xyz.x, xyz.y, xyz.z, q.x, q.y, q.z, q.w)
    if not all(map(math.isfinite, values)) or abs(math.hypot(*values[3:]) - 1) > 1e-3:
        raise ValueError('invalid_pose')
    yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
    return xyz.x, xyz.y, yaw


def scan_message(header, ranges, *, angle_step=INCREMENT):
    msg = LaserScan()
    msg.header = header
    msg.angle_min = -math.pi
    msg.angle_increment = angle_step
    msg.angle_max = -math.pi + (BINS - 1) * angle_step
    msg.scan_time = 0.1
    msg.range_min, msg.range_max = RANGE_MIN, RANGE_MAX
    msg.ranges = ranges.tolist()
    return msg


class RingCaptureRows:
    """Native PointCloud2 records; used only by the existing diagnostic writer."""
    def __init__(self, stream):
        self.stream = stream

    def writerow(self, row):
        header, raw = row
        self.stream.write(len(header).to_bytes(4, 'little'))
        self.stream.write(header)
        self.stream.write(raw)


class DiagnosticSink:
    """FIFO for opt-in P11 CSVs; the sensor executor never writes these files."""
    def __init__(self, outputs):
        self.outputs = outputs
        self.rows = Queue(maxsize=4096)
        self.error = None
        self.thread = Thread(target=self.drain, name='p11-csv', daemon=True)
        self.thread.start()

    def drain(self):
        try:
            while (entry := self.rows.get()) is not None:
                key, row = entry
                writer, stream = self.outputs[key]
                writer.writerow(row)
                stream.flush()
        except Exception as error:
            self.error = self.error or ('p11_diagnostic_write_failed', error)
        finally:
            for _, stream in self.outputs.values():
                try:
                    stream.close()
                except OSError as error:
                    self.error = self.error or ('p11_diagnostic_close_failed', error)

    def check(self):
        if self.error is not None:
            reason, error = self.error
            raise RuntimeError(reason) from error

    def append(self, key, row):
        self.check()
        try:
            self.rows.put_nowait((key, row))
        except Full as error:
            self.error = self.error or ('p11_diagnostic_backlog', error)
            self.check()

    def close(self):
        # This can wait only after the ROS spin loop has ended.
        if self.thread.is_alive():
            try:
                self.rows.put(None, timeout=1.)
            except Full as error:
                self.error = self.error or ('p11_diagnostic_shutdown_timeout', error)
            self.thread.join(timeout=5.)
            if self.thread.is_alive():
                raise RuntimeError('p11_diagnostic_shutdown_timeout')
        self.check()


class Localization(Node):
    def __init__(self):
        super().__init__('lidar_localization')
        self.tf = Buffer(node=self)
        self.listener = TransformListener(self.tf, self)
        self.limits = []
        for key, default in [('max_age_s', 0.5), ('max_xy_std_m', 0.20),
                             ('max_yaw_std_rad', 0.25)]:
            value = self.declare_parameter(key, default).value
            if not math.isfinite(value) or value <= 0:
                raise ValueError(key)
            self.limits.append(value)
        self.native_wall_angles = self.declare_parameter('native_wall_angles',False).value
        self.native_wall_observed = False
        self.native_wall_trace_rows = 0
        self.ring_budget = {'context': 4*1024**2, 'gap': 22*1024**2}
        self.ring_cap_noted = set()
        self.ring_capture_active = False
        self.min_wall_bins = self.declare_parameter('min_wall_bins', 12).value
        if not 1 <= self.min_wall_bins <= BINS:
            raise ValueError('min_wall_bins')
        self.nav = self.create_publisher(LaserScan, '/training/lidar/scan', 1)
        self.walls = self.create_publisher(LaserScan, '/training/lidar/walls', 1)
        prefix = '/training/localization/'
        self.valid = self.create_publisher(Bool, prefix + 'valid', 1)
        self.reason = self.create_publisher(String, prefix + 'reason', 1)
        self.pose = self.create_publisher(PoseStamped, prefix + 'pose', 1)
        self.create_subscription(PointCloud2, '/training/lidar/points', self.on_cloud,
                                 qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.on_pose, 1)
        self.scans = deque(maxlen=24)
        self.pending_cloud = None
        self.cloud_retry = self.create_timer(0.002, self.retry_cloud, autostart=False)
        self.last_fix = None
        self.last_sent = 0
        self.last_clock = 0
        self.recovering = False
        self.resume_after_ns = None
        self.last_resume_rx_ns = None
        self.last_cloud_time = 0.0
        self.failure = 'waiting_for_lidar'
        self.stream = None
        output = self.declare_parameter('trajectory', '').value
        if output:
            self.stream = Path(output).expanduser().open('x', encoding='utf-8', newline='')
            self.writer = csv.writer(self.stream)
            self.writer.writerow(['stamp_ns', 'x', 'y', 'yaw', 'odom_x', 'odom_y', 'odom_yaw'])
        self.input_trace = None
        self.diagnostic_sink = None
        self.trace_rows = 0
        diagnostic = self.declare_parameter('input_trace', '').value
        if diagnostic:
            self.input_trace = Path(diagnostic).expanduser().open(
                'x', encoding='utf-8', newline='', buffering=1)
            self.input_writer = csv.writer(self.input_trace)
            self.input_writer.writerow(
                ['event', 'receipt_steady_ns', 'local_clock_ns', 'source_stamp_ns', 'detail'])
            outputs = {'input': (self.input_writer, self.input_trace)}
            if self.native_wall_angles:
                raw = Path(diagnostic).expanduser().parent.joinpath('native-ring-cloud.bin').open('xb')
                outputs['rings'] = (RingCaptureRows(raw), raw)
                self.ring_capture_active = True
            if self.stream:
                outputs['trajectory'] = (self.writer, self.stream)
            self.diagnostic_sink = DiagnosticSink(outputs)
        # Keep detecting stream loss even when /clock stops.
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(0.05, self.guard, clock=self.steady)

    def diagnostic_fault(self):
        self.valid.publish(Bool(data=False))
        self.reason.publish(String(data='diagnostic_sink_fault'))

    def append_diagnostic(self, key, row):
        try:
            self.diagnostic_sink.append(key, row)
        except RuntimeError:
            self.diagnostic_fault()
            raise

    def trace_input(self, event, stamp_ns=0, detail='', received_ns=None):
        if self.diagnostic_sink is not None:
            if self.trace_rows >= 200_000:
                self.diagnostic_fault()
                raise RuntimeError('p11_diagnostic_row_limit')
            self.append_diagnostic('input', (
                event, received_ns or time.monotonic_ns(), self.last_clock, stamp_ns, detail))
            self.trace_rows += 1

    def trace_native_wall_ranges(self, stamp_ns, received_ns, walls):
        # Evidence only: fixed-width exact LaserScan float32 payload, including
        # +inf for unavailable columns. No ROS publication or file I/O here.
        if self.native_wall_trace_rows < NATIVE_WALL_TRACE_LIMIT:
            encoded = b64encode(walls.astype('<f4', copy=False).tobytes()).decode('ascii')
            self.trace_input('native_wall_ranges', stamp_ns, encoded, received_ns)
        elif self.native_wall_trace_rows == NATIVE_WALL_TRACE_LIMIT:
            self.trace_input('native_wall_ranges_capped', stamp_ns, '', received_ns)
        else:
            return
        self.native_wall_trace_rows += 1

    def trace_native_ring_cloud(self, cloud, stamp_ns, ingress):
        if not self.ring_capture_active:
            return
        # Choose storage density only, using the already-received AMCL prior.
        # Neither the route nor any candidate reads these records or coordinates.
        prior = self.last_fix
        prior_stamp = None
        pos = None
        gap = False
        if prior is not None and prior.header.frame_id == 'map':
            t = prior.header.stamp
            prior_stamp = int(t.sec)*10**9 + int(t.nanosec)
            point = prior.pose.pose.position
            if math.isfinite(point.x) and math.isfinite(point.y):
                pos = [point.x, point.y]
                gap = (0 <= stamp_ns-prior_stamp <= 500_000_000 and
                       .04 <= point.x <= .18 and -.10 <= point.y <= .18)
        tier = 'gap' if gap else 'context'
        if not gap and self.native_wall_trace_rows % 30:
            return
        if tier in self.ring_cap_noted:
            return
        n = len(cloud.data)
        fields = [(f.name,int(f.offset),int(f.datatype),int(f.count)) for f in cloud.fields]
        if not (cloud.width == 360 and cloud.height == 16 and 0 < n == cloud.height*cloud.row_step <= 512*1024
                and 0 < len(fields) <= 32 and all(len(f[0]) <= 64 for f in fields)):
            self.trace_input('native_ring_layout_unsupported',stamp_ns,'',ingress)
            self.ring_capture_active = False
            return
        header = json.dumps(dict(schema=1,tier=tier,stamp_ns=stamp_ns,ingress_ns=ingress,
                                 frame_id=cloud.header.frame_id,width=cloud.width,height=cloud.height,
                                 point_step=cloud.point_step,row_step=cloud.row_step,
                                 bigendian=bool(cloud.is_bigendian),dense=bool(cloud.is_dense),
                                 fields=fields,bytes=n,selection_prior_stamp_ns=prior_stamp,
                                 selection_prior_xy=pos),separators=(',',':'),allow_nan=False).encode('ascii')
        size = 4+len(header)+n
        if size > self.ring_budget[tier]:
            self.trace_input('native_ring_budget',stamp_ns,tier,ingress)
            self.ring_cap_noted.add(tier)
            return
        self.ring_budget[tier] -= size
        self.append_diagnostic('rings',(header,bytes(cloud.data)))

    def phase_start(self):
        if self.diagnostic_sink is not None:
            return time.monotonic_ns(), time.thread_time_ns()
        return None

    def trace_slow(self, phase, began, stamp):
        if began is not None:
            wall = time.monotonic_ns() - began[0]
            if wall >= 20_000_000:
                cpu = time.thread_time_ns() - began[1]
                self.trace_input('slow_' + phase, stamp, f'wall_ns={wall};cpu_ns={cpu}')

    def status(self, reason):
        self.valid.publish(Bool(data=reason is None))
        self.reason.publish(String(data=reason or 'ok'))
        self.trace_input('validity', self.last_sent, reason or 'ok')

    def invalidate(self, reason):
        self.pending_cloud = None
        self.cloud_retry.cancel()
        self.scans.clear()
        self.last_fix = None
        self.failure = reason
        self.status(reason)

    def clock_ns(self):
        # Observe changes in the callbacks too: a reset and a queued AMCL
        # message can both precede the next steady-clock guard tick.
        now = self.get_clock().now().nanoseconds
        previous, self.last_clock = self.last_clock, now
        if now < previous:
            self.last_sent = 0
            self.recovering = False
            self.resume_after_ns = None
            self.last_resume_rx_ns = None
            self.invalidate('clock_reset')
            return None
        return now

    def on_cloud(self, cloud):
        began = self.phase_start()
        received = time.monotonic()
        now = self.clock_ns()
        if began is not None:
            t = cloud.header.stamp
            raw_stamp = t.sec * 10**9 + t.nanosec
            self.trace_input('cloud', raw_stamp, cloud.header.frame_id, began[0])
            self.trace_slow('ingress', began, raw_stamp)
        if now is None:
            return
        when = Time.from_msg(cloud.header.stamp)
        if cloud.header.frame_id != 'lidar_link':
            return self.invalidate('bad_lidar_frame')
        if self.pending_cloud is not None:
            if when <= self.pending_cloud[1]:
                return self.invalidate('nonmonotonic_lidar')
            self.drain_cloud(now)
            if self.pending_cloud is not None:
                return self.invalidate('bad_lidar_stamp')
        lead = when.nanoseconds - now
        if (when.nanoseconds <= 0 or lead > LIDAR_CLOCK_LEAD_NS
                or -lead * 1e-9 > self.limits[0]):
            return self.invalidate('bad_lidar_stamp')
        if self.scans and when.nanoseconds <= self.scans[-1]:
            return self.invalidate('nonmonotonic_lidar')
        if lead > 0:
            self.pending_cloud = (cloud, when, began, received)
            self.cloud_retry.reset()
            return
        self.process_cloud(cloud, when, began, received, now)

    def retry_cloud(self):
        now = self.clock_ns()
        if now is not None:
            self.drain_cloud(now)

    def drain_cloud(self, now):
        if self.pending_cloud is None or now < self.pending_cloud[1].nanoseconds:
            return
        pending = self.pending_cloud
        self.pending_cloud = None
        self.cloud_retry.cancel()
        self.process_cloud(*pending, now)

    def process_cloud(self, cloud, when, began, received, now):
        age = (now - when.nanoseconds) * 1e-9
        if not 0 <= age <= self.limits[0]:
            return self.invalidate('bad_lidar_stamp')
        try:
            started = self.phase_start()
            try:
                tf = self.tf.lookup_transform('base_footprint', 'lidar_link', when).transform
            finally:
                self.trace_slow('tf', started, when.nanoseconds)
            t, q = tf.translation, tf.rotation
            offset = (t.x, t.y, t.z)
            check_extrinsics(offset, (q.x, q.y, q.z, q.w))
            started = self.phase_start()
            try:
                if self.native_wall_angles and (cloud.width,cloud.height) != (
                        NATIVE_LIDAR_COLUMNS,NATIVE_LIDAR_RINGS):
                    raise ValueError('native_wall_organized_layout')
                nav,walls = project(xyz_array(cloud),offset,native_wall_angles=self.native_wall_angles)
            finally:
                self.trace_slow('projection', started, when.nanoseconds)
        except TransformException:
            return self.invalidate('missing_lidar_tf')
        except (ValueError, BufferError, TypeError) as exc:
            return self.invalidate(str(exc))
        if np.isfinite(nav).any():
            started = self.phase_start()
            self.nav.publish(scan_message(cloud.header, nav))
            self.trace_slow('nav_publish', started, when.nanoseconds)
            self.trace_input('projected_nav', when.nanoseconds)
        if self.native_wall_angles and began is not None:
            self.trace_native_ring_cloud(cloud,when.nanoseconds,began[0])
            self.trace_native_wall_ranges(when.nanoseconds, began[0], walls)
        finite_walls = np.isfinite(walls)
        count = finite_walls.sum()
        # Native columns 0 and 359 are the same physical azimuth (±pi).
        if self.native_wall_angles and finite_walls[0] and finite_walls[-1]:
            count -= 1
        if count < self.min_wall_bins:
            return self.invalidate('too_few_wall_returns')
        self.scans.append(when.nanoseconds)
        self.last_cloud_time = received
        angle_step = NATIVE_WALL_INCREMENT if self.native_wall_angles else INCREMENT
        self.walls.publish(scan_message(cloud.header,walls,angle_step=angle_step))
        if self.native_wall_angles and not self.native_wall_observed:
            self.trace_input('native_wall_profile',when.nanoseconds,
                             f'columns={cloud.width};rings={cloud.height};step_rad={angle_step:.16g};finite={count}')
            self.native_wall_observed = True
        if not self.recovering:
            self.failure = 'waiting_for_amcl'

    def reject_fix(self, reason):
        self.last_fix = None
        self.failure = reason
        self.status(reason)

    def expire_resume_gap(self, now):
        # A queued fix is discarded, so last_fix may be empty for the entire
        # recovery. Detect a separate outage by receipt time, not stamp age
        # or time since the original barrier. Check before overwriting the
        # receipt clock, including when the callback beats the watchdog.
        if (self.last_resume_rx_ns is not None and
                (now - self.last_resume_rx_ns) * 1e-9 > self.limits[0]):
            self.resume_after_ns = None
            self.last_resume_rx_ns = None
            self.last_fix = None
            self.failure = 'stale_pose'

    def on_pose(self, msg):
        received = time.monotonic_ns() if self.input_trace else None
        now = self.clock_ns()
        if self.input_trace:
            t = msg.header.stamp
            self.trace_input('amcl', t.sec * 10**9 + t.nanosec, msg.header.frame_id, received)
        if now is None:
            return
        self.expire_resume_gap(now)
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        # A returning callback can race the 50 ms watchdog and overwrite
        # an expired fix before the watchdog sees it.
        if self.last_fix is not None and self.scans:
            old = Time.from_msg(self.last_fix.header.stamp).nanoseconds
            scan_age = (now - self.scans[-1]) * 1e-9
            if (now - old) * 1e-9 > self.limits[0] and 0 <= scan_age <= self.limits[0]:
                self.recovering = True
        if msg.header.frame_id != 'map' or stamp not in self.scans or stamp < self.last_sent:
            return self.reject_fix('unmatched_amcl_fix')
        if stamp > now:
            return self.reject_fix('stale_pose')
        if self.recovering:
            # Matched backlog is still a continuous stream, not a new gap.
            # Only eligible frames below may actually establish a barrier.
            self.last_resume_rx_ns = now
            reason = localization_error(now * 1e-9, self.scans[-1] * 1e-9,
                                        stamp * 1e-9, msg.pose.covariance, *self.limits)
            if reason:
                return self.reject_fix(reason)
            # Freeze exactly once at callback receipt, not at the next guard.
            # Even a matching, recent pose may be queued from the outage.
            if self.resume_after_ns is None:
                self.resume_after_ns = now
            if stamp <= self.resume_after_ns:
                return self.reject_fix('waiting_for_fresh_amcl')
        self.last_fix = msg

    def guard(self):
        if self.diagnostic_sink is not None:
            try:
                self.diagnostic_sink.check()
            except RuntimeError:
                self.diagnostic_fault()
                raise
        now = self.clock_ns()
        if now is None:
            return
        self.drain_cloud(now)
        if self.scans and time.monotonic() - self.last_cloud_time > 1.0:
            return self.invalidate('lidar_timeout')
        self.expire_resume_gap(now)
        if not self.scans or self.last_fix is None:
            return self.status(self.failure)
        msg = self.last_fix
        when = Time.from_msg(msg.header.stamp)
        reason = localization_error(now * 1e-9, self.scans[-1] * 1e-9,
                                    when.nanoseconds * 1e-9, msg.pose.covariance, *self.limits)
        if reason == 'stale_pose':
            self.recovering = True
            return self.reject_fix(reason)
        if reason:
            return self.status(reason)
        if self.recovering and (self.resume_after_ns is None or
                                when.nanoseconds <= self.resume_after_ns or
                                when.nanoseconds not in self.scans):
            return self.reject_fix('waiting_for_fresh_amcl')
        try:
            m = self.tf.lookup_transform('map', 'odom', when).transform
            planar(m.translation, m.rotation)
            tf = self.tf.lookup_transform('odom', 'base_footprint', when).transform
            odom = planar(tf.translation, tf.rotation)
            pose = planar(msg.pose.pose.position, msg.pose.pose.orientation)
        except TransformException:
            return self.status('missing_map_or_odom_tf')
        except ValueError as exc:
            return self.status(str(exc))
        self.recovering = False
        self.resume_after_ns = None
        self.last_resume_rx_ns = None
        self.status(None)
        if when.nanoseconds > self.last_sent:
            self.last_sent = when.nanoseconds
            self.pose.publish(PoseStamped(header=msg.header, pose=msg.pose.pose))
            self.trace_input('guarded_fix', when.nanoseconds)
            if self.stream:
                row = (self.last_sent, *pose, *odom)
                if self.diagnostic_sink is not None:
                    self.append_diagnostic('trajectory', row)
                else:
                    self.writer.writerow(row)
                    self.stream.flush()

    def destroy_node(self):
        try:
            if self.diagnostic_sink is not None:
                self.diagnostic_sink.close()
            elif self.stream:
                self.stream.close()
        finally:
            result = super().destroy_node()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = Localization()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
