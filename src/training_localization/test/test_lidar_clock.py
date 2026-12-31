"""Exercise clock deferral with real ROS messages, timers, and projection."""

from math import cos, sin
import unittest

from geometry_msgs.msg import TransformStamped
import rclpy
from rclpy.time import Time
from sensor_msgs.msg import PointField
from sensor_msgs_py.point_cloud2 import create_cloud
from std_msgs.msg import Header

from training_localization.node import Localization


class LidarClockTest(unittest.TestCase):
    def setUp(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        self.node = Localization()
        self.addCleanup(self.node.destroy_node)
        self.clock = self.node.get_clock()
        self.clock._set_ros_time_is_active(True)
        self.set_clock(52_096)
        transform = TransformStamped(
            header=Header(frame_id='base_footprint'), child_frame_id='lidar_link')
        transform.transform.translation.x = -0.06
        transform.transform.translation.z = 0.40
        transform.transform.rotation.w = 1.0
        self.node.tf.set_transform_static(transform, 'test')

    def set_clock(self, ms):
        self.clock.set_ros_time_override(Time(nanoseconds=ms * 1_000_000))

    def cloud(self, ms):
        header = Header(stamp=Time(nanoseconds=ms * 1_000_000).to_msg(),
                        frame_id='lidar_link')
        fields = [PointField(name=name, offset=4 * index, datatype=PointField.FLOAT32, count=1)
                  for index, name in enumerate('xyz')]
        return create_cloud(header, fields, [(cos(i * 0.1), sin(i * 0.1), 0.0)
                                             for i in range(64)])

    def test_four_milliseconds_ahead_waits_and_preserves_stamp(self):
        self.node.on_cloud(self.cloud(52_100))
        self.assertIsNotNone(self.node.pending_cloud)
        self.assertFalse(self.node.scans)
        self.assertEqual(self.node.failure, 'waiting_for_lidar')
        self.set_clock(52_098)
        self.node.retry_cloud()
        self.assertFalse(self.node.scans)
        self.set_clock(52_100)
        self.node.retry_cloud()
        self.assertEqual(list(self.node.scans), [52_100_000_000])
        self.assertTrue(self.node.cloud_retry.is_canceled())

    def test_old_and_far_future_are_invalid(self):
        for stamp in (51_595, 52_117):
            with self.subTest(stamp=stamp):
                self.node.on_cloud(self.cloud(stamp))
                self.assertEqual(self.node.failure, 'bad_lidar_stamp')
                self.assertIsNone(self.node.pending_cloud)

    def test_out_of_order_while_pending_invalidates(self):
        self.node.on_cloud(self.cloud(52_100))
        self.node.on_cloud(self.cloud(52_098))
        self.assertEqual(self.node.failure, 'nonmonotonic_lidar')
        self.assertIsNone(self.node.pending_cloud)

    def test_clock_reset_discards_pending_cloud(self):
        self.node.on_cloud(self.cloud(52_100))
        self.set_clock(50_000)
        self.node.guard()
        self.assertEqual(self.node.failure, 'clock_reset')
        self.assertIsNone(self.node.pending_cloud)
        self.assertTrue(self.node.cloud_retry.is_canceled())
