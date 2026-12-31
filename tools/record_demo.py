#!/usr/bin/env python3
"""Film a running Gazebo session with a passive observer and ROS telemetry."""
import argparse
from pathlib import Path
from queue import Empty, Queue
from time import monotonic

import cv2
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.msgs10.image_pb2 import Image
from gz.transport13 import Node
import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool

from check_sim import Check, JointState, Odometry, TOPIC, TwistStamped, WHEELS, stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['keyboard', 'pickup', 'alignment'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--seconds', type=float, default=20)
    args = parser.parse_args()
    pickup = args.mode == 'pickup'
    pose = '1.55 -0.58 0.74 0 0.42 1.99' if pickup else '0.75 -1.05 1.17 0 0.61 2.33'
    if args.mode == 'alignment':
        pose = '0.65 -1.75 1.85 0 0.70 1.64'
    sdf = f"""<sdf version="1.9"><model name="observer"><static>true</static>
      <pose>{pose}</pose><link name="observer"><sensor name="view" type="camera">
      <always_on>true</always_on><update_rate>15</update_rate><topic>/observer</topic>
      <camera><horizontal_fov>1.22</horizontal_fov>
      <image><width>960</width><height>540</height><format>R8G8B8</format></image>
      <clip><near>0.04</near><far>10</far></clip></camera></sensor></link></model></sdf>"""
    transport = Node()
    ok, result = transport.request('/world/training_room/create', EntityFactory(sdf=sdf),
                                   EntityFactory, Boolean, 5000)
    if not ok or not result.data:
        raise RuntimeError('Failed to add observer. Start a fresh simulation with sensors enabled.')
    frames = Queue()
    transport.subscribe(Image, '/observer', frames.put)
    rclpy.init(args=[])
    node = Check()
    node.watch(JointState, '/joint_states')
    node.watch(Odometry, '/base_controller/odom')
    node.watch(TwistStamped, TOPIC)
    node.watch(Bool, '/suction/sealed', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    video = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), 15, (960, 640))
    if not video.isOpened():
        raise RuntimeError('Cannot open video output')
    end = monotonic() + args.seconds
    count = 0
    try:
        while monotonic() < end:
            if args.mode == 'alignment' and args.output.with_suffix('.stop').exists():
                break
            rclpy.spin_once(node, timeout_sec=0.005)
            try:
                msg = frames.get_nowait()
            except Empty:
                continue
            joints = node.data.get('/joint_states')
            odom = node.data.get('/base_controller/odom')
            if joints is None or odom is None:
                continue
            image = np.frombuffer(msg.data, np.uint8).reshape(540, 960, 3)
            canvas = np.full((640, 960, 3), (36, 27, 18), np.uint8)
            canvas[:540] = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            t = stamp(joints.header.stamp)
            if pickup:
                seal = node.data.get('/suction/sealed')
                state = 'unknown' if seal is None else ('SEALED' if seal.data else 'open')
                q = dict(zip(joints.name, joints.position))
                angles = '   '.join(f'{q[f"arm_{k}_joint"]:+.3f}' for k in range(1, 5))
                lines = [f'PICKUP    {t:.2f} s     Suction: {state}', f'Arm joints (rad)    {angles}']
            else:
                cmd = node.data.get(TOPIC)
                status = 'No recent command'
                if cmd is not None and t - stamp(cmd.header.stamp) < 0.5:
                    status = f'Command    v {cmd.twist.linear.x:+.2f}    w {cmd.twist.angular.z:+.2f}'
                v = dict(zip(joints.name, joints.velocity))
                wheels = '  '.join(f'{v[name]:+.2f}' for name in WHEELS)
                twist = odom.twist.twist
                lines = [f'DRIVE    {t:.2f} s    {status}',
                         f'Wheels L / R   {wheels}    Odom   {twist.linear.x:+.2f}   {twist.angular.z:+.2f}']
                if args.mode == 'alignment':
                    seal = node.data.get('/suction/sealed')
                    if seal is not None:
                        lines[0] += '    SEALED' if seal.data else '    Seal open'
            for index, line in enumerate(lines):
                cv2.putText(canvas, line, (26, 578 + 38*index), cv2.FONT_HERSHEY_SIMPLEX,
                            0.67, (215, 240, 245), 1, cv2.LINE_AA)
            video.write(canvas)
            count += 1
            if count == 1:
                print('Recording', flush=True)
    finally:
        video.release()
        transport.unsubscribe('/observer')
        node.destroy_node()
        rclpy.shutdown()
    if not count:
        raise RuntimeError('No observer frames and telemetry received')


if __name__ == '__main__':
    main()
