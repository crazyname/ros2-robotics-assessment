#!/usr/bin/env python3
"""Exercise the alignment node with isolated ROS observations and no simulated robot."""
import csv
from pathlib import Path
import sys
from time import monotonic

from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from std_srvs.srv import SetBool
from training_vision.msg import Target


class Fixture(Node):
    def __init__(self, writer):
        super().__init__('alignment_fixture')
        self.targets = self.create_publisher(Target, '/training/vision/target', 1)
        self.odometry = self.create_publisher(Odometry, '/base_controller/odom', 1)
        self.command = self.create_subscription(
            TwistStamped, '/base_controller/cmd_vel', self.receive, 10,
        )
        self.service = self.create_client(SetBool, '/training/alignment/enable')
        self.writer = writer
        self.commands = []
        self.phase = ''

    def receive(self, message):
        pair = message.twist.linear.x, message.twist.angular.z
        self.commands.append(pair)
        self.writer.writerow([self.phase, self.get_clock().now().nanoseconds, *pair])

    def feed(self, phase, state, x=0., y=0., seconds=0.65, stale=False):
        self.phase = phase
        self.commands.clear()
        deadline = monotonic() + seconds
        while monotonic() < deadline:
            stamp = self.get_clock().now().to_msg()
            odom = Odometry()
            odom.header.stamp = stamp
            odom.header.frame_id, odom.child_frame_id = 'odom', 'base_footprint'
            odom.pose.pose.orientation.w = 1.0
            self.odometry.publish(odom)
            if state is not None:
                target = Target()
                target.header.stamp = stamp
                target.header.frame_id = 'base_footprint'
                if stale:
                    target.header.stamp.sec -= 1
                target.target_class, target.state = 'tool', state
                target.position.x, target.position.y = x, y
                self.targets.publish(target)
            next_send = monotonic() + 0.05
            while monotonic() < next_send:
                rclpy.spin_once(self, timeout_sec=max(0.0, next_send - monotonic()))
        return self.commands.copy()

    def arm(self):
        request = SetBool.Request()
        request.data = True
        future = self.service.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
        if not future.done() or not future.result().success:
            raise RuntimeError('Alignment did not arm')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python3 tools/check_alignment.py /path/to/trace.csv')
    trace = Path(sys.argv[1])
    trace.parent.mkdir(parents=True, exist_ok=True)
    rclpy.init(args=[])
    with trace.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['phase', 'clock_ns', 'linear', 'angular'])
        node = Fixture(writer)
        try:
            require(node.service.wait_for_service(timeout_sec=10.0), 'Alignment service missing')
            node.feed('prearm', Target.VALID, 1.0, 0.32)
            node.arm()
            left = node.feed('left', Target.VALID, 1.0, 0.32)
            require(any(v == 0 and 0.0 < w <= 0.40 for v, w in left), 'Wrong left command')
            right = node.feed('right', Target.VALID, 1.0, -0.32)
            require(any(v == 0 and -0.40 <= w < 0 for v, w in right), 'Wrong right command')
            approach = node.feed('approach', Target.VALID, 0.82, 0.01)
            require(any(0 < v <= 0.15 for v, _ in approach), 'Approach failed')
            invalid = node.feed('invalid_depth_or_tf', Target.FAULT)
            require(invalid and invalid[-1] == (0, 0), 'No zero command after invalid input')
            node.feed('reacquire', Target.VALID, 0.82, 0.01)
            absent = node.feed('missing', None, seconds=1.)
            require(absent and absent[-1] == (0, 0), 'No zero command after stream stopped')
            stale = node.feed('stale', Target.VALID, 0.82, 0., stale=True)
            require(stale and stale[-1] == (0, 0), 'No zero command with stale stamps')
            goal = node.feed('verify_goal', Target.VALID, 0.445, 0.0, seconds=1.0)
            require(goal and all(command == (0, 0) for command in goal),
                    'Goal confirmation did not hold zero speed')
            finished = node.feed('goal_complete', Target.VALID, 0.9, 0.0)
            require(not finished, 'Finished alignment resumed without rearming')
            print('Alignment sign, limits, fault stops and completion verified with isolated inputs')
        finally:
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
