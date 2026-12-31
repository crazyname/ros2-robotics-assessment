"""Exercise remapped Gazebo camera and odometry streams in an isolated test domain."""
import csv
from pathlib import Path
import sys
from time import monotonic

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import SetBool
from training_vision.msg import Target
from check_sim import Check, JointState, Odometry, TOPIC, TwistStamped, WHEELS, stamp


class Relay(Check):
    def __init__(self, stream):
        super().__init__()
        self.phase = 'startup'
        self.fault = ''
        self.frozen = {}
        self.outputs = {}
        for key, kind in [('image', Image), ('depth_image', Image), ('camera_info', CameraInfo),
                          ('odom', Odometry)]:
            topic = '/base_controller/odom' if key == 'odom' else '/training/camera/' + key
            self.outputs[key] = self.create_publisher(kind, '/fixture/' + key, 2)
            self.create_subscription(kind, topic, lambda msg, k=key: self.relay(k, msg),
                                     qos_profile_sensor_data if key == 'odom' else 2)
        self.watch(Target, '/training/vision/target', 1)
        self.watch(JointState, '/joint_states')
        self.watch(TwistStamped, TOPIC, 1)
        self.enable = self.create_client(SetBool, '/training/alignment/enable')
        self.writer = csv.writer(stream)
        self.writer.writerow(['phase', 'sim_time', 'target_stamp', 'state', 'reason', 'cmd_stamp',
                              'linear', 'angular', *WHEELS])
        self.create_timer(0.05, self.sample)

    def relay(self, key, msg):
        if key == self.fault:
            return
        if key != 'odom':
            if self.fault == 'missing_tf':
                msg.header.frame_id = 'absent_optical_frame'
            if self.fault == 'stale':
                msg.header.stamp.sec -= 2
            if self.fault == 'duplicate':
                msg = self.frozen.setdefault(key, msg)
        self.outputs[key].publish(msg)

    def sample(self):
        if not all(t in self.data for t in (TOPIC, '/joint_states', '/training/vision/target')):
            return
        cmd, joints, target = (self.data[t] for t in (TOPIC, '/joint_states', '/training/vision/target'))
        wheels = dict(zip(joints.name, joints.velocity))
        self.writer.writerow([self.phase, stamp(joints.header.stamp), stamp(target.header.stamp),
                              target.state, target.reason, stamp(cmd.header.stamp), cmd.twist.linear.x,
                              cmd.twist.angular.z, *(wheels[name] for name in WHEELS)])

    def switch(self, enabled, expected=True):
        future = self.enable.call_async(SetBool.Request(data=enabled))
        rclpy.spin_until_future_complete(self, future, timeout_sec=4)
        if not future.done() or future.result().success != expected:
            raise RuntimeError(f'Unexpected enable response in {self.phase}')
        print(self.phase, enabled, future.result().message, flush=True)

    def pause(self, seconds):
        until = monotonic() + seconds
        self.wait(lambda: monotonic() >= until, seconds + 2)

    def stopped(self):
        joints = self.data['/joint_states']
        v = dict(zip(joints.name, joints.velocity))
        cmd = self.data[TOPIC].twist
        return (cmd.linear.x == cmd.angular.z == 0 and max(abs(v[w]) for w in WHEELS) < 0.12
                and 0 <= self.get_clock().now().nanoseconds/1e9 - stamp(joints.header.stamp) < .4)

    def run(self):
        self.wait(lambda: self.enable.service_is_ready() and '/training/vision/target' in self.data
                  and self.data['/training/vision/target'].forward_clear, 75)
        self.phase = 'second_publisher'
        other = self.create_publisher(TwistStamped, TOPIC, 1)
        self.pause(1)
        zero = TwistStamped()
        zero.header.stamp = self.get_clock().now().to_msg()
        other.publish(zero)
        self.switch(True, False)
        self.destroy_publisher(other)
        self.pause(1)
        for fault in ('image', 'depth_image', 'missing_tf', 'stale', 'odom', 'duplicate'):
            self.phase = 'before_' + fault
            self.switch(True)
            self.wait(lambda: self.data[TOPIC].twist.linear.x > 0, 4)
            self.pause(.25)
            self.phase = self.fault = fault
            start = self.get_clock().now().nanoseconds/1e9
            self.pause(1.3)
            if not self.stopped() or stamp(self.data[TOPIC].header.stamp) <= start:
                raise RuntimeError(f'No verified stop for {fault}')
            self.switch(False)
            self.phase = 'restore_' + fault
            restore_t = self.get_clock().now().nanoseconds/1e9
            self.fault = ''
            self.pause(.8)
            self.wait(lambda: (stamp(self.data['/training/vision/target'].header.stamp) > restore_t
                               and self.data['/training/vision/target'].forward_clear), 5)
        self.phase = 'recovered'
        self.switch(True)
        self.wait(lambda: self.data[TOPIC].twist.linear.x > 0, 5)
        self.switch(False)
        self.wait(self.stopped, 3)


if __name__ == '__main__':
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    with Path(sys.argv[1]).open('x', newline='') as output:
        node = Relay(output)
        try:
            node.run()
        finally:
            if node.enable.service_is_ready():
                node.switch(False)
            node.destroy_node()
            rclpy.shutdown()
