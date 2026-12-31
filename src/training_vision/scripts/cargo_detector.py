#!/usr/bin/env python3
"""Detect and localize the requested cargo class without scene truth."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
import json
import os
from pathlib import Path
from math import ceil, isfinite
from time import monotonic, monotonic_ns

import cv2
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from training_vision.msg import Target

from cargo_geometry import CLASSES, box_center, box_yaw, forward_clear, overlap, shared_top, separate_far_return


class Detector(Node):
    def __init__(self):
        super().__init__('cargo_detector')
        from ultralytics import YOLO

        weights = Path(self.declare_parameter('weights', '').value).expanduser()
        self.target_class = self.declare_parameter('target_class', 'tool').value
        self.confidence = self.declare_parameter('confidence', 0.35).value
        self.track_conf = self.declare_parameter('tracking_confidence', self.confidence).value
        if not 0 < self.track_conf <= self.confidence:
            raise ValueError('tracking_confidence must be positive and at most confidence')
        self.device = self.declare_parameter('device', 'cpu').value
        warm_predictor = self.declare_parameter('warm_predictor', False).value
        short_motion_receipt = self.declare_parameter('short_motion_receipt', False).value
        self.receipt_key = None
        self.rgbd_size = (480, 270) if short_motion_receipt else (640, 360)
        self.observe_yaw = short_motion_receipt and os.getenv('M1_BOX_YAW') == '1'
        self.rgbd_profile_logged = False
        if short_motion_receipt:
            self.receipt_key = bytes.fromhex(os.environ.pop('M1_OPTICAL_RECEIPT_KEY', ''))
            if len(self.receipt_key) != 32:
                raise ValueError('missing_private_m1_receipt_key')
        face_out = os.environ.pop('M1_FACE_SINK', '')
        self.face_out = Path(face_out) if face_out and self.receipt_key is not None else None
        self.face_request = None
        self.face_captures = self.face_last_stamp = 0
        self.max_age = self.declare_parameter('max_age', 0.35).value
        if (self.target_class not in CLASSES or not 0 < self.confidence <= 1
                or self.max_age <= 0 or not weights.is_file()):
            raise ValueError('Require a valid class, confidence, max_age and local weights file')
        self.model = YOLO(str(weights), task='detect')
        if tuple(self.model.names.get(i) for i in range(len(self.model.names))) != CLASSES:
            raise ValueError('Weights must contain food, tool, instrument and medicine in order')
        self.worker = ThreadPoolExecutor(max_workers=1)
        if warm_predictor:
            started = monotonic()
            # Execute the real first predict on the same worker and input
            # format as live RGB. Discard output before any target endpoint.
            try:
                width, height = self.rgbd_size
                self.worker.submit(self.infer, np.zeros((height, width, 3), dtype=np.uint8)).result()
            except BaseException:
                self.worker.shutdown(wait=False, cancel_futures=True)
                raise
            self.get_logger().info(f'Predictor warmup complete in {monotonic() - started:.3f}s; '
                                   'synthetic result discarded')
        self.bridge = CvBridge()
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self)
        self.publisher = self.create_publisher(Target, '/training/vision/target', 1)
        self.overlay = self.create_publisher(Image, '/training/vision/overlay', qos_profile_sensor_data)
        self.info = None
        self.receipt = (self.create_publisher(String, '/m1/depth_evidence/lock_receipt', 4)
                        if short_motion_receipt else None)
        self.pair_receipts = {} if short_motion_receipt else None
        self.exact_infos = {} if short_motion_receipt else None
        self.exact_pair_ns = self.exact_used_ns = self.exact_drop_count = 0
        self.unresolved_frames = 0
        self.ambiguous_diagnostic_frames = 0
        self.inputs = [
            Subscriber(self, Image, '/training/camera/' + name, qos_profile=4)
            for name in ('image', 'depth_image')
        ]
        self.sync = ApproximateTimeSynchronizer(self.inputs, queue_size=5, slop=0.025)
        self.sync.registerCallback(self.queue_frame)
        self.create_subscription(CameraInfo, '/training/camera/camera_info', self.calibration, 5)
        self.pending = None
        self.result = None
        self.previous = None
        self.last_valid = 0.0
        # The executor alone consumes the latest pair/result and publishes.
        # Keep the timer for missed wakes and the unpaired-frame timeout.
        self.optical_wake = (self.create_guard_condition(self.process_latest)
                             if short_motion_receipt else None)
        self.create_timer(0.02, self.process_latest)
        self.add_on_set_parameters_callback(self._on_parameters)

    def _on_parameters(self, params):
        for param in params:
            if param.name == 'target_class':
                if param.value not in CLASSES:
                    return SetParametersResult(successful=False, reason='invalid target_class')
                if param.value != self.target_class:
                    self.target_class = param.value
                    self.previous = None
                    self.last_valid = 0.0
                    self.get_logger().info(f'Switched target_class to {self.target_class}')
        return SetParametersResult(successful=True)

    def wake_optical(self, _future=None):
        # The inference worker may signal readiness, never process ROS data.
        # main joins it before destroying the node and this guard condition.
        if self.optical_wake is not None and rclpy.ok(context=self.context):
            self.optical_wake.trigger()

    def calibration(self, info):
        if self.exact_infos is None:
            self.info = info
            return
        stamp = self.stamp_ns(info)
        if stamp <= self.exact_used_ns:
            # The first lookup consumed this calibration, but the inference
            # may not have issued evidence. A repeat poisons that live pair.
            key = (stamp, stamp)
            if key in self.pair_receipts:
                self.pair_receipts[key] = None
            return
        if stamp > 0:
            # Keep original arrivals across independent camera topic queues.
            self.exact_infos[stamp] = (None if stamp in self.exact_infos else
                                       (info, monotonic_ns()))
            if len(self.exact_infos) > 4:
                del self.exact_infos[min(self.exact_infos)]
            if (self.pending is not None and self.stamp_ns(self.pending[0]) == stamp
                    and self.exact_infos.get(stamp) is not None):
                self.wake_optical()

    @staticmethod
    def stamp_ns(msg):
        stamp = msg.header.stamp
        return stamp.sec * 10**9 + stamp.nanosec

    def queue_frame(self, rgb, depth):
        if self.pair_receipts is None:
            self.pending = (rgb, depth, self.info, monotonic())
            return
        received = monotonic_ns()
        key = self.stamp_ns(rgb), self.stamp_ns(depth)
        if key[0] != key[1] or key[0] <= 0:
            return
        if key[0] <= self.exact_pair_ns:
            if key in self.pair_receipts:
                self.pair_receipts[key] = None
            return
        self.exact_pair_ns = key[0]
        self.pair_receipts[key] = received
        if len(self.pair_receipts) > 16:
            del self.pair_receipts[next(iter(self.pair_receipts))]
        self.pending = (rgb, depth, None, received / 1_000_000_000)
        if self.exact_infos.get(key[0]) is not None:
            self.wake_optical()

    def exact_calibration(self, stamp):
        """Bounded rendezvous, with no substitution or refreshed ingress."""
        key = (stamp, stamp)
        received = self.pair_receipts.get(key)
        entry = self.exact_infos.get(stamp)
        if (received is not None and entry is not None and
                abs(entry[1] - received) <= 20_000_000):
            self.exact_used_ns = stamp
            return self.exact_infos.pop(stamp)[0]
        if (received is None or stamp in self.exact_infos or
                monotonic_ns() - received >= 20_000_000):
            self.exact_used_ns = stamp
            self.exact_infos.pop(stamp, None)
            self.pair_receipts.pop(key, None)
            self.pending = None
            if self.exact_drop_count < 4:
                self.exact_drop_count += 1
                self.get_logger().info(f'M1_EXACT_RGBD_UNJOINED rgb_ns={stamp} paired_rx_ns={received}')
        return None

    def age(self, stamp):
        return (self.get_clock().now() - Time.from_msg(
            stamp, clock_type=self.get_clock().clock_type)).nanoseconds * 1e-9

    def observation(self, stamp, state, reason):
        message = Target()
        message.header.stamp = stamp
        message.header.frame_id = 'base_footprint'
        message.target_class = self.target_class
        message.state = state
        message.reason = reason
        return message

    def same_box_witness(self, row, diagnostics, winner, depth, info, transform):
        if (row['target_state'] != Target.VALID or row['raw_same_class_count'] != 2 or
                not row['rgb_ns'] == row['depth_ns'] == row['calibration_info_ns'] or
                winner is None or len(diagnostics) != 2):
            return None
        other = next(q for q in diagnostics.values() if q is not winner)
        if self.observe_yaw and other['stock'] != 'overlap_depth_duplicate':
            far = separate_far_return(depth, winner['xyxy'], other['xyxy'], info, transform,
                                      row['position_m'])
            if far is not None and box_yaw(depth, winner['xyxy'], info, transform,
                                          row['position_m']) is not None:
                return dict(rule='separate_far_depth', near=winner['xyxy'], far=other['xyxy'],
                            min_x=far)
        if other['stock'] != 'overlap_depth_duplicate':
            return None

        patch = None
        if self.observe_yaw:
            patch = shared_top(depth, winner['xyxy'], other['xyxy'], info, transform, row['position_m'])
        values = []
        for candidate in (winner, other):
            box, conf, point = candidate['xyxy'], candidate['confidence'], candidate['depth_point_m']
            if point is None or any(v is None for v in [*box, conf, *point]):
                return None
            if not (6 <= box[0] < box[2] <= self.rgbd_size[0] - 6 and
                    6 <= box[1] < box[3] <= self.rgbd_size[1] - (6 if patch is None else 0) and
                    self.confidence <= conf <= 1 and .4 < point[0] < 1.2 and
                    abs(point[1]) < .35 and .17 < point[2] < .23):
                return None
            values.append([candidate['index'], *box, conf, *point])
        if (overlap(np.array(values[0][1:5]), np.array(values[1][1:5])) < .98 or
                np.linalg.norm(np.subtract(values[0][6:], values[1][6:])) > .002):
            return None
        # Winner first, and the second row was suppressed by stock overlap+depth
        # on these very original images. Both stock projected centres survive.
        return dict(rule='stock_overlap_depth' if patch is None else 'shared_top_78', rows=values)

    def capture_stationary_faces(self, rgb, depth, info, stamped_tf, selected, row, stock_payload):
        if self.face_out is None or self.face_captures >= 3 or row['effective_same_class_count'] != 1:
            return
        request_path = self.face_out / 'request.json'
        try:
            if self.face_request is None:
                if not request_path.is_file():
                    return
                with request_path.open('rb') as request_file:
                    payload, mac = json.loads(request_file.read(1025))
                sig = hmac.digest(self.receipt_key, b'm1-face-request:' + payload.encode(), 'sha256').hex()
                if not hmac.compare_digest(mac, sig):
                    raise ValueError('unbound face request')
                self.face_request = json.loads(payload)
            request = self.face_request
            stamp, now = row['rgb_ns'], monotonic_ns()
            if (stamp <= max(request['after_ns'], self.face_last_stamp)
                    or not request['after_rx_ns'] < row['paired_rx_ns'] <= now < request['deadline_rx_ns']):
                return
            box = tuple(float(v) for v in selected[0])
            if not (all(map(isfinite, box)) and 0 <= box[0] < box[2] <= 480 and 0 <= box[1] < box[3] <= 270):
                raise ValueError('invalid original winner rectangle')
            x0, y0, x1, y1 = int(box[0]), int(box[1]), ceil(box[2]), ceil(box[3])

            def extract(msg, encoding, bpp):
                if ((msg.width, msg.height, msg.encoding) != (480, 270, encoding)
                        or not 480*bpp <= msg.step <= 480*bpp+256 or len(msg.data) != msg.step*270):
                    raise ValueError('unexpected native face raster layout')
                data = memoryview(msg.data)
                crop = b''.join(data[y*msg.step+x0*bpp:y*msg.step+x1*bpp] for y in range(y0, y1))
                return crop, dict(encoding=encoding, step=msg.step, bigendian=bool(msg.is_bigendian),
                                  source_sha256=hashlib.sha256(data).hexdigest())

            color, color_layout = extract(rgb, 'rgb8', 3)
            raster, depth_layout = extract(depth, '32FC1', 4)
            pose = stamped_tf.transform
            pack = color + raster
            metadata = dict(
                run_id=request['run_id'], rgb_ns=stamp, depth_ns=row['depth_ns'],
                info_ns=row['calibration_info_ns'], paired_rx_ns=row['paired_rx_ns'],
                capture_rx_ns=now, frame=rgb.header.frame_id, tf_parent=stamped_tf.header.frame_id,
                tf_child=stamped_tf.child_frame_id, tf_lookup_ns=stamp,
                tf_returned_ns=self.stamp_ns(stamped_tf),
                native_size=[rgb.width, rgb.height], k=list(info.k), translation=[pose.translation.x, pose.translation.y, pose.translation.z],
                quaternion=[pose.rotation.x, pose.rotation.y, pose.rotation.z, pose.rotation.w],
                bbox=box, crop=(x0, y0, x1, y1), target=row['position_m'],
                rgb=color_layout, depth=depth_layout,
                stock_sha256=hashlib.sha256(stock_payload.encode()).hexdigest(),
                raster_sha256=hashlib.sha256(pack).hexdigest())
            payload = json.dumps(metadata, separators=(',', ':'), allow_nan=False)
            mac = hmac.digest(self.receipt_key, b'm1-face-evidence:' + payload.encode(), 'sha256').hex()
            stem = self.face_out / f'face-{self.face_captures}'
            stem.with_suffix('.rgbd').write_bytes(pack)
            temp = stem.with_suffix('.tmp')
            temp.write_text(json.dumps([payload, mac], separators=(',', ':')))
            temp.replace(stem.with_suffix('.json'))
            self.face_last_stamp = stamp
            self.face_captures += 1
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.face_captures = 3
            self.get_logger().warning('stationary face capture blocked: ' + str(error))

    def accept_result(self):
        rgb, depth, info, received, stamped_tf, future = self.result
        transform = stamped_tf.transform
        self.result = None
        pair_rx = None
        if self.receipt is not None:
            rgb_ns, depth_ns = self.stamp_ns(rgb), self.stamp_ns(depth)
            pair_rx = self.pair_receipts.pop((rgb_ns, depth_ns), None)
            if pair_rx is None:
                return
        if not 0 <= self.age(rgb.header.stamp) <= self.max_age or monotonic() - received > self.max_age:
            self.publisher.publish(self.observation(rgb.header.stamp, Target.FAULT, 'stale inference'))
            return
        try:
            image, boxes = future.result()
            raw_count = (sum(CLASSES[i] == self.target_class for _, _, i in boxes)
                         if pair_rx is not None else 0)
            diagnostics = ({} if raw_count == 2 or
                           (raw_count > 2 and self.ambiguous_diagnostic_frames < 3) else None)
            raw_depth = self.bridge.imgmsg_to_cv2(depth, desired_encoding='passthrough')
            metres = raw_depth.astype(np.float32)
            if depth.encoding == '16UC1':
                metres *= 0.001
            candidates = []
            matching_boxes = False
            partial = False
            for ordinal, (box, confidence, category) in enumerate(boxes):
                raw = None
                if (diagnostics is not None and len(diagnostics) < 4
                        and CLASSES[category] == self.target_class):
                    raw = dict(index=ordinal, xyxy=[float(v) if np.isfinite(v) else None for v in box],
                               confidence=confidence if np.isfinite(confidence) else None,
                               stock='eligible_not_selected', depth_point_m=None)
                    diagnostics[id(box)] = raw
                weak = confidence < self.confidence
                if weak and (self.previous is None or monotonic() - self.last_valid > 1.0
                             or CLASSES[category] != self.target_class
                             or overlap(box, self.previous[0]) < 0.50):
                    if raw is not None:
                        raw['stock'] = 'weak_without_prior_overlap'
                    continue
                coords = np.rint(box).astype(int)
                cv2.rectangle(image, tuple(coords[:2]), tuple(coords[2:]), (0, 210, 100), 2)
                cv2.putText(image, f'{CLASSES[category]} {confidence:.2f}', tuple(coords[:2]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 210, 100), 1)
                if CLASSES[category] != self.target_class:
                    continue
                # A sliver of the front face can disappear through the upper
                # edge as the base turns. Require a usable view before lock.
                clipped_side = box[0] < 6 or box[2] > rgb.width - 6
                clipped_top = box[1] < 3 and box[3] < rgb.height * 0.21
                if self.previous is None and (clipped_side or clipped_top):
                    partial = True
                    if raw is not None:
                        raw['stock'] = 'clipped_before_lock'
                    continue
                matching_boxes = True
                position = box_center(metres, box, info, transform)
                if (self.observe_yaw and position is not None and .40 < position[0] < .61
                        and box[3] >= rgb.height-5):
                    refined = box_yaw(metres, box, info, transform, position, refine=True)
                    if refined is not None:
                        position = refined
                if raw is not None and position is not None:
                    raw['depth_point_m'] = [float(v) if np.isfinite(v) else None for v in position]
                if position is not None and position[0] > 0:
                    if not weak or np.linalg.norm(position[:2] - self.previous[2][:2]) < 0.06:
                        candidates.append((box, confidence, position))
                    elif raw is not None:
                        raw['stock'] = 'weak_depth_mismatch'
                elif raw is not None:
                    raw['stock'] = 'invalid_depth'
            selected = self.select(candidates, diagnostics)
            if selected is not None:
                self.last_valid = monotonic()
                self.previous = selected
                _, confidence, position = selected
                message = self.observation(rgb.header.stamp, Target.VALID, '')
                message.confidence = confidence
                message.position.x, message.position.y, message.position.z = map(float, position)
            elif matching_boxes or not np.any(np.isfinite(metres) & (metres >= 0.2) & (metres <= 5.0)):
                message = self.observation(rgb.header.stamp, Target.FAULT, 'depth or target association invalid')
            else:
                reason = 'partial view before lock' if partial else 'class absent'
                message = self.observation(rgb.header.stamp, Target.NO_TARGET, reason)
                message.forward_clear = forward_clear(metres, info, transform)
            if pair_rx is not None:
                # A3 raw-count receipt before stock filtering or association.
                row = dict(rgb_ns=rgb_ns, depth_ns=depth_ns, calibration_info_ns=self.stamp_ns(info),
                           paired_rx_ns=pair_rx, target_state=int(message.state),
                           target_class=message.target_class, target_frame=message.header.frame_id,
                           confidence=float(message.confidence),
                           position_m=[message.position.x, message.position.y, message.position.z],
                           raw_same_class_count=raw_count, effective_same_class_count=raw_count)
                if diagnostics:
                    winner = diagnostics.get(id(selected[0])) if selected is not None else None
                    if winner is not None:
                        winner['stock'] = 'selected'
                    duplicate = self.same_box_witness(row, diagnostics, winner, metres, info, transform)
                    if duplicate is not None:
                        if duplicate['rule'] == 'separate_far_depth':
                            row.update(effective_same_class_count=1, distinct_far=duplicate)
                        else:
                            row.update(effective_same_class_count=1, same_box=duplicate)
                if (self.observe_yaw and diagnostics and row['effective_same_class_count'] > 1
                        and self.unresolved_frames < 4):
                    self.unresolved_frames += 1
                    self.get_logger().info('M1_UNRESOLVED ' + json.dumps(
                        dict(stamp=rgb_ns, boxes=list(diagnostics.values())), allow_nan=False))
                if diagnostics and self.ambiguous_diagnostic_frames < 3:
                    # Existing archived detector stdout, no extra topics or bytes
                    # of image data. The full signed count never changes.
                    self.ambiguous_diagnostic_frames += 1
                    evidence = dict(rgb_ns=rgb_ns, depth_ns=depth_ns, info_ns=self.stamp_ns(info),
                                    paired_rx_ns=pair_rx, width=rgb.width, height=rgb.height,
                                    total=raw_count, omitted=raw_count-len(diagnostics),
                                    selected_outside_capture=selected is not None and winner is None,
                                    effective_same_class_count=row['effective_same_class_count'],
                                    rows=list(diagnostics.values()))
                    self.get_logger().info('M1_RAW_TOOL_AMBIGUITY ' +
                                           json.dumps(evidence, separators=(',', ':'), allow_nan=False))
                if self.observe_yaw and selected is not None:
                    row['box_yaw_rad'] = box_yaw(metres, selected[0], info, transform, selected[2])
                payload = json.dumps(row, separators=(',', ':'), allow_nan=False)
                mac = hmac.digest(self.receipt_key, payload.encode('utf-8'), 'sha256').hex()
                self.receipt.publish(String(data=json.dumps(dict(payload=payload, mac=mac))))
            self.publisher.publish(message)
            if pair_rx is not None and selected is not None and self.face_out is not None:
                self.capture_stationary_faces(rgb, depth, info, stamped_tf, selected, row, payload)
            annotated = self.bridge.cv2_to_imgmsg(image, encoding='bgr8')
            annotated.header = rgb.header
            self.overlay.publish(annotated)
        except Exception as error:
            self.publisher.publish(self.observation(rgb.header.stamp, Target.FAULT, str(error)))
            self.get_logger().error(str(error), throttle_duration_sec=2.0)

    def select(self, candidates, diagnostics=None):
        def mark(candidate, reason):
            row = diagnostics.get(id(candidate[0])) if diagnostics is not None else None
            if row is not None:
                row['stock'] = reason

        if self.previous is not None and monotonic() - self.last_valid > 1.0:
            self.previous = None
        if not candidates:
            return None
        # End-to-end YOLO may return two boxes around the same physical cube.
        # Only merge overlapping observations with coincident depth centres.
        distinct = []
        for candidate in sorted(candidates, key=lambda item: item[1], reverse=True):
            if not any(overlap(other[0], candidate[0]) > 0.60 and
                       np.linalg.norm(other[2][:2] - candidate[2][:2]) < 0.04
                       for other in distinct):
                distinct.append(candidate)
            elif diagnostics is not None:
                mark(candidate, 'overlap_depth_duplicate')
        candidates = distinct
        if self.previous is None:
            return max(candidates, key=lambda item: item[1] - 0.15*np.linalg.norm(item[2][:2]))
        old_box, _, old_point = self.previous
        scored = []
        for candidate in candidates:
            distance = np.linalg.norm(old_point[:2] - candidate[2][:2])
            iou = overlap(old_box, candidate[0])
            if distance < 0.22 and (iou >= 0.08 or distance < 0.08):
                scored.append((distance + 0.12*(1 - iou), candidate))
            elif diagnostics is not None:
                mark(candidate, 'outside_stock_association')
        scored.sort(key=lambda item: item[0])
        if not scored or len(scored) > 1 and scored[1][0] - scored[0][0] < 0.04:
            if diagnostics is not None:
                for _, candidate in scored:
                    mark(candidate, 'ambiguous_stock_association')
            return None
        return scored[0][1]

    def process_latest(self):
        if self.result is not None:
            if not self.result[-1].done():
                return
            self.accept_result()
        if self.pending is None:
            return
        rgb, depth, info, received = self.pending
        if self.exact_infos is not None:
            info = self.exact_calibration(self.stamp_ns(rgb))
            if info is None:
                return
        self.pending = None
        stamp = rgb.header.stamp
        try:
            if not 0 <= self.age(stamp) <= self.max_age:
                raise ValueError('stale image')
            if info is None or abs(self.age(info.header.stamp) - self.age(stamp)) > 0.75:
                raise ValueError('no current camera calibration')
            if (not rgb.header.frame_id or rgb.header.frame_id != depth.header.frame_id
                    or rgb.header.frame_id != info.header.frame_id):
                raise ValueError('RGB, depth and intrinsics frame mismatch')
            if ((rgb.width, rgb.height) != (depth.width, depth.height)
                    or (rgb.width, rgb.height) != (info.width, info.height)
                    or depth.encoding not in ('16UC1', '32FC1')):
                raise ValueError('invalid RGB-D dimensions or depth encoding')
            if self.receipt is not None and (rgb.width, rgb.height) != self.rgbd_size:
                raise ValueError('unexpected native M1 RGB-D dimensions')
            stamped_tf = self.buffer.lookup_transform(
                'base_footprint', rgb.header.frame_id, Time.from_msg(stamp),
            )
            rgb_array = self.bridge.imgmsg_to_cv2(rgb, desired_encoding='bgr8')
            if self.receipt is not None and not self.rgbd_profile_logged:
                intrinsics = [float(v) for v in info.k]
                if len(intrinsics) != 9 or not np.isfinite(intrinsics).all() or min(
                        intrinsics[0], intrinsics[4]) <= 0:
                    raise ValueError('invalid native M1 RGB-D intrinsics')
                self.get_logger().info('M1_NATIVE_RGBD_PROFILE ' + json.dumps(dict(
                    width=rgb.width, height=rgb.height, rgb_encoding=rgb.encoding,
                    depth_encoding=depth.encoding, rgb_ns=self.stamp_ns(rgb),
                    depth_ns=self.stamp_ns(depth), info_ns=self.stamp_ns(info),
                    k=intrinsics), separators=(',', ':'), allow_nan=False))
                self.rgbd_profile_logged = True
            # Snapshot the tracked class on the ROS thread. Initial acquisition
            # still uses the normal scale exclusively.
            retry_class = self.target_class if self.previous is not None else None
            future = self.worker.submit(self.infer, rgb_array, retry_class)
            self.result = (rgb, depth, info, received, stamped_tf, future)
            if self.optical_wake is not None:
                future.add_done_callback(self.wake_optical)
        except (TransformException, ValueError) as error:
            self.publisher.publish(self.observation(stamp, Target.FAULT, str(error)))

    def infer(self, image, retry_class=None):
        result = self.model.predict(
            image, device=self.device, imgsz=640, conf=self.track_conf, verbose=False,
        )[0]
        # Retry only this RGB frame. Keep the original stamp and all gates.
        if retry_class and not any(CLASSES[int(i)] == retry_class
                                   for i in result.boxes.cls.cpu().numpy()):
            result = self.model.predict(
                image, device=self.device, imgsz=800, conf=self.track_conf, verbose=False,
            )[0]
        return image.copy(), [
            (row[:4], float(row[4]), int(row[5]))
            for row in result.boxes.data.cpu().numpy()
        ]


def main():
    rclpy.init()
    detector = None
    try:
        detector = Detector()
        rclpy.spin(detector)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if detector is not None:
            detector.worker.shutdown(wait=True, cancel_futures=True)
            detector.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
