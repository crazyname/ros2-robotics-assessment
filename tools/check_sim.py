#!/usr/bin/env python3
"""Record repeatable original-simulator and control checks."""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, JointState

WHEELS = ('front_left_wheel_joint', 'rear_left_wheel_joint',
          'front_right_wheel_joint', 'rear_right_wheel_joint')
ARM = tuple(f'arm_{index}_joint' for index in range(1, 5))
TOPIC = '/base_controller/cmd_vel'


class Check(Node):
    def __init__(self):
        super().__init__('training_sim_check')
        self.data = {}
        self.inputs = []

    def watch(self, message, topic, qos=qos_profile_sensor_data):
        self.inputs.append(self.create_subscription(
            message, topic, lambda event: self.data.__setitem__(topic, event), qos,
        ))

    def wait(self, predicate, seconds):
        end = monotonic() + seconds
        while rclpy.ok() and monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if predicate():
                return
        raise RuntimeError('Expected simulator feedback did not arrive before the deadline')


def stamp(value):
    return value.sec + value.nanosec*1e-9


def camera(check, output, save_depth):
    streams = {
        '/clock': Clock, '/training/camera/image': Image,
        '/training/camera/depth_image': Image, '/training/camera/camera_info': CameraInfo,
    }
    for topic, type_ in streams.items():
        if type_ is Image:
            check.watch(type_, topic, qos=2)
        else:
            check.watch(type_, topic)
    try:
        check.wait(lambda: all(topic in check.data for topic in streams), 40)
    except RuntimeError as error:
        raise RuntimeError(f'Missing streams: {sorted(set(streams) - check.data.keys())}') from error
    first = stamp(check.data['/clock'].clock)
    check.wait(lambda: stamp(check.data['/clock'].clock) > first + 0.15, 15)
    check.wait(lambda: min(stamp(check.data[topic].header.stamp) for topic in streams if topic != '/clock')
               > max(first + 0.15, 0.5), 20)
    rgb = check.data['/training/camera/image']
    depth = check.data['/training/camera/depth_image']
    info = check.data['/training/camera/camera_info']
    if ((rgb.width, rgb.height) != (depth.width, depth.height)
            or (rgb.width, rgb.height) != (info.width, info.height)):
        raise RuntimeError('Unexpected camera stream dimensions')
    image = CvBridge().imgmsg_to_cv2(rgb, desired_encoding='bgr8')
    if not cv2.imwrite(str(output / 'rgb.png'), image):
        raise RuntimeError('Failed to write original camera frame')
    if save_depth:
        pixels = CvBridge().imgmsg_to_cv2(depth, desired_encoding='passthrough')
        np.savez_compressed(output / 'depth.npz', depth=pixels, encoding=depth.encoding)
    sample = {
        'clock_start': first, 'clock_end': stamp(check.data['/clock'].clock),
        'width': rgb.width, 'height': rgb.height, 'rgb': rgb.encoding, 'depth': depth.encoding,
        'frames': [rgb.header.frame_id, depth.header.frame_id, info.header.frame_id],
        'stamps': [stamp(msg.header.stamp) for msg in [rgb, depth, info]], 'k': list(info.k),
    }
    (output / 'camera.json').write_text(json.dumps(sample, indent=2), encoding='utf-8')
    print(sample)


def motion(check, output):
    check.watch(JointState, '/joint_states')
    check.watch(Odometry, '/base_controller/odom')
    command = check.create_publisher(TwistStamped, TOPIC, 1)
    check.wait(lambda: '/joint_states' in check.data and '/base_controller/odom' in check.data
               and command.get_subscription_count() > 0 and check.get_clock().now().nanoseconds > 0,
               40)
    if check.count_publishers(TOPIC) != 1:
        raise RuntimeError('Stop competing command publishers before this test')
    phases = (
        ('forward', 0.12, 0.0, 1.0),
        ('reverse', -0.12, 0.0, 1.0),
        ('left', 0.0, 0.35, 1.0),
        ('right', 0.0, -0.35, 1.0),
        ('explicit_stop', 0.0, 0.0, 0.8),
        ('before_dropout', 0.12, 0.0, 1.0),
        ('dropout', None, None, 1.5),
    )
    origin = check.get_clock().now()
    results = {}
    with (output / 'motion.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['phase', 'sim_time', 'cmd_stamp', 'cmd_linear', 'cmd_angular',
                         'joint_stamp', *WHEELS, 'odom_stamp', 'odom_linear', 'odom_angular'])
        for name, linear, angular, duration in phases:
            start = check.get_clock().now()
            end_wall = monotonic() + 12
            next_command = start
            while (check.get_clock().now() - start).nanoseconds < duration*1e9:
                rclpy.spin_once(check, timeout_sec=0.025)
                if monotonic() > end_wall:
                    raise RuntimeError(f'Simulation clock stalled during {name}')
                now = check.get_clock().now()
                if now < next_command:
                    continue
                next_command = now + Duration(seconds=0.05)
                msg = TwistStamped()
                msg.header.stamp = now.to_msg()
                if linear is not None:
                    msg.twist.linear.x = linear
                    msg.twist.angular.z = angular
                    command.publish(msg)
                joints = check.data['/joint_states']
                odom = check.data['/base_controller/odom']
                velocities = dict(zip(joints.name, joints.velocity))
                if not all(joint in velocities for joint in (*WHEELS, *ARM)):
                    raise RuntimeError('Missing expected joint feedback')
                wheels = [velocities[joint] for joint in WHEELS]
                writer.writerow([name, (now - origin).nanoseconds*1e-9,
                                 now.nanoseconds*1e-9 if linear is not None else '', linear, angular,
                                 stamp(joints.header.stamp), *wheels, stamp(odom.header.stamp),
                                 odom.twist.twist.linear.x, odom.twist.twist.angular.z])
                if (now - start).nanoseconds > (duration - 0.3)*1e9:
                    results.setdefault(name, []).append(wheels)
    signs = {
        'forward': (1, 1, 1, 1), 'reverse': (-1, -1, -1, -1),
        'left': (-1, -1, 1, 1), 'right': (1, 1, -1, -1),
    }
    for phase, expected in signs.items():
        samples = results[phase]
        means = [sum(column)/len(samples) for column in zip(*samples)]
        if min(value*sign for value, sign in zip(means, expected)) < 0.08:
            raise RuntimeError(f'Unexpected wheel response in {phase}: {means}')
    for phase in ('explicit_stop', 'dropout'):
        if max(abs(value) for row in results[phase] for value in row) > 0.12:
            raise RuntimeError(f'Wheels still moving in phase {phase}')
    print('Four-wheel direction, explicit stop and no-zero-command dropout checks passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('camera', 'motion'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--save-depth', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    node = Check()
    try:
        if args.mode == 'camera':
            camera(node, args.output, args.save_depth)
        else:
            motion(node, args.output)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
