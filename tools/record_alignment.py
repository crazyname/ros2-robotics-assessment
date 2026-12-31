#!/usr/bin/env python3
"""Record vision alignment versus feedback and capture the annotated camera."""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_srvs.srv import SetBool, Trigger
from training_vision.msg import Target


class Recorder(Node):
    def __init__(self, output):
        super().__init__('alignment_recorder')
        self.writer = csv.writer(output)
        self.writer.writerow(['rgb_time', 'class', 'state', 'reason', 'x', 'y', 'confidence',
                              'cmd_linear', 'cmd_angular', 'odom_linear', 'odom_angular'])
        self.latest = None
        self.goal_since = None
        self.last_odom = self.last_command = 0.0
        self.last_stamp = None
        self.confirmations = 0
        self.done = False
        self.run_id = None
        self.zero_stamp = None
        self.outcome = 'not armed'
        self.last_image = 0.0
        self.command = TwistStamped()
        self.odom = Odometry()
        self.frame = None
        self.bridge = CvBridge()
        self.create_subscription(Target, '/training/vision/target', self.target, 10)
        self.create_subscription(TwistStamped, '/base_controller/cmd_vel', self.update_command, 10)
        self.create_subscription(Odometry, '/base_controller/odom', self.update_odom, qos_profile_sensor_data)
        self.create_subscription(Image, '/training/vision/overlay', self.update_image, qos_profile_sensor_data)
        self.enable = self.create_client(SetBool, '/training/alignment/enable')
        self.status = self.create_client(Trigger, '/training/alignment/status')

    def update_command(self, command):
        if command.twist.linear.x or command.twist.angular.z:
            self.zero_stamp = None
        self.command = command
        self.last_command = monotonic()

    def update_odom(self, odom):
        self.odom = odom
        self.last_odom = monotonic()

    def update_image(self, image):
        self.frame = self.bridge.imgmsg_to_cv2(image, desired_encoding='bgr8')
        self.last_image = monotonic()
        self.image_stamp = image.header.stamp

    def fresh(self, stamp):
        age = self.get_clock().now().nanoseconds - stamp.sec*10**9 - stamp.nanosec
        return 0 <= age < 400_000_000 and (stamp.sec or stamp.nanosec)

    def poll_status(self):
        future = self.status.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, future, timeout_sec=1)
        if not future.done():
            raise RuntimeError('Status service timed out')
        reply = future.result()
        self.accept_status(reply)

    def accept_status(self, reply):
        run, self.outcome = reply.message.split(' ', 1)
        if run != self.run_id:
            self.run_id = None
            raise RuntimeError('Alignment run changed')
        if reply.success != (self.outcome == 'aligned and stopped'):
            raise RuntimeError('Inconsistent controller status')
        if self.outcome != 'running' and not reply.success:
            raise RuntimeError(self.outcome)

    def target(self, target):
        self.latest = target
        stamp = target.header.stamp
        valid = target.state == Target.VALID
        velocity = self.odom.twist.twist
        self.writer.writerow([
            stamp.sec + stamp.nanosec*1e-9, target.target_class, target.state, target.reason,
            target.position.x if valid else '', target.position.y if valid else '', target.confidence,
            self.command.twist.linear.x, self.command.twist.angular.z,
            velocity.linear.x, velocity.angular.z,
        ])
        now = monotonic()
        current = stamp.sec + stamp.nanosec*1e-9
        if not self.run_id:
            return
        # The controller stops publishing after completion. Latch only a fresh
        # zero observed around the transition, never a previous run's command.
        if (self.outcome == 'aligned and stopped' and self.last_command >= self.armed_at
                and now - self.last_command < 0.4 and self.fresh(self.command.header.stamp)
                and self.command.twist.linear.x == 0 and self.command.twist.angular.z == 0):
            zero = self.command.header.stamp
            self.zero_stamp = zero.sec + zero.nanosec*1e-9
        at_goal = (valid and self.outcome == 'aligned and stopped'
                   and target.target_class == self.category and target.header.frame_id == 'base_footprint'
                   and now - min(self.last_odom, self.last_image) < 0.4
                   and self.zero_stamp is not None and self.fresh(stamp)
                   and self.fresh(self.odom.header.stamp) and self.fresh(self.image_stamp)
                   and abs(target.position.x - self.x) <= self.tolerance
                   and abs(target.position.y - self.y) <= self.tolerance
                   and abs(velocity.linear.x) < 0.015 and abs(velocity.angular.z) < 0.035
                   and self.command.twist.linear.x == 0 and self.command.twist.angular.z == 0)
        if not at_goal or self.last_stamp is None or not 0 < current - self.last_stamp < 0.4:
            self.goal_since = None
            self.confirmations = 0
        self.last_stamp = current
        if at_goal:
            if self.goal_since is None:
                self.goal_since = now
            self.confirmations += 1
            self.done = self.confirmations >= 5 and now - self.goal_since > 0.8

    def switch(self, state):
        request = SetBool.Request()
        request.data = state
        response = self.enable.call_async(request)
        rclpy.spin_until_future_complete(self, response, timeout_sec=4)
        if not response.done() or not response.result().success:
            raise RuntimeError(response.result().message if response.done() else 'Enable service timed out')
        if state:
            run, self.category, x, y, tolerance, drive = response.result().message.split()
            self.run_id = run
            self.x, self.y, self.tolerance = map(float, (x, y, tolerance))
            self.armed_at = monotonic()
            self.outcome = 'running'
            if drive != '1' or self.latest.target_class != self.category:
                self.switch(False)
                raise RuntimeError('Recording requires drive:=true and matching target class')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seconds', type=float, default=65.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    with (args.output / 'alignment.csv').open('w', newline='') as stream:
        recorder = Recorder(stream)
        video = None
        armed = False
        try:
            start = monotonic()
            while (recorder.latest is None or recorder.latest.state == Target.FAULT
                   or recorder.frame is None) and monotonic() - start < 40:
                rclpy.spin_once(recorder, timeout_sec=0.1)
            if recorder.latest is None or recorder.latest.state == Target.FAULT or recorder.frame is None:
                raise RuntimeError('Detector did not produce a usable observation and overlay')
            if not recorder.enable.wait_for_service(timeout_sec=4) or not recorder.status.wait_for_service(timeout_sec=4):
                raise RuntimeError('Alignment enable service unavailable')
            recorder.switch(True)
            armed = True
            start = next_frame = next_poll = monotonic()
            while monotonic() - start < args.seconds and not recorder.done:
                rclpy.spin_once(recorder, timeout_sec=0.04)
                if monotonic() >= next_poll:
                    recorder.poll_status()
                    next_poll = monotonic() + 0.2
                if recorder.frame is None or monotonic() < next_frame:
                    continue
                next_frame += 0.1
                frame = recorder.frame.copy()
                if video is None:
                    height, width = frame.shape[:2]
                    video = cv2.VideoWriter(str(args.output / 'camera.mp4'),
                                            cv2.VideoWriter_fourcc(*'mp4v'), 10, (width, height))
                    if not video.isOpened():
                        raise RuntimeError('Could not open camera video')
                target = recorder.latest
                status = (f'{target.target_class}: x={target.position.x:.3f} y={target.position.y:.3f} m'
                          if target.state == Target.VALID else f'{target.target_class}: {target.reason}')
                cv2.putText(frame, status, (12, 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.53, (40, 220, 100), 2)
                twist = recorder.command.twist
                cv2.putText(frame, f'{recorder.outcome}  v={twist.linear.x:.3f} w={twist.angular.z:.3f}',
                            (12, frame.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 2)
                video.write(frame)
            result = {'settled_in_window': recorder.done, 'run': recorder.run_id,
                      'zero_stamp': recorder.zero_stamp,
                      'outcome': recorder.outcome, 'class': recorder.category,
                      'goal': [recorder.x, recorder.y], 'tolerance': recorder.tolerance}
            if recorder.latest is not None and recorder.latest.state == Target.VALID:
                result.update(x=recorder.latest.position.x, y=recorder.latest.position.y)
            (args.output / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
            if not recorder.done:
                raise RuntimeError('Alignment did not reach a verified stopped pose')
        except Exception as error:
            failure = {'settled_in_window': False, 'run': recorder.run_id,
                       'outcome': recorder.outcome, 'error': str(error)}
            (args.output / 'result.json').write_text(json.dumps(failure, indent=2), encoding='utf-8')
            raise
        finally:
            if video is not None:
                video.release()
            if armed and recorder.run_id and recorder.outcome == 'running':
                recorder.switch(False)
            recorder.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
