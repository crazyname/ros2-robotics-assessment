"""Exercise the real recording callback without a running robot."""
import io
from unittest.mock import patch

import rclpy
from rclpy.time import Time
from record_alignment import Recorder, Target, Trigger


def main():
    rclpy.init()
    node = Recorder(io.StringIO())
    node.run_id, node.category = 'fixture', 'tool'
    node.x, node.y, node.tolerance = 0.445, 0., 0.010
    node.armed_at = 1.
    target = Target()
    target.header.frame_id = 'base_footprint'
    target.target_class = 'tool'
    target.state = Target.VALID
    target.position.x = 0.460
    node.outcome = 'running'

    def replay(label, expected=False, stale=False, missing=False, repeat=False, old_zero=False):
        node.done = False
        node.zero_stamp = None
        node.last_stamp = None
        with patch('record_alignment.monotonic') as wall, patch.object(node.get_clock(), 'now') as clock:
            for i in range(12):
                wall.return_value = 10 + i/10
                clock.return_value = Time(nanoseconds=10**10 + i*10**8)
                stamp = clock.return_value.to_msg()
                node.odom.header.stamp = node.command.header.stamp = node.image_stamp = stamp
                if old_zero:
                    node.command.header.stamp = Time(seconds=1).to_msg()
                node.update_odom(node.odom)
                node.update_command(node.command)
                node.last_image = 1 if missing else wall.return_value
                target.header.stamp = Time(seconds=1).to_msg() if stale else stamp
                if repeat:
                    target.header.stamp = Time(seconds=10).to_msg()
                node.target(target)
                if not expected and node.done:
                    raise AssertionError(label)
        assert node.done == expected, label
        print(label, node.done)

    try:
        replay('15 mm error, 10 mm tolerance, zero speed')
        node.outcome = 'aligned and stopped'
        replay('15 mm error despite terminal status')
        target.position.x = 0.445
        replay('stale RGB stamp', stale=True)
        replay('overlay interrupted', missing=True)
        replay('repeated frame', repeat=True)
        replay('stale zero command', old_zero=True)
        target.target_class = 'medicine'
        replay('wrong class')
        target.target_class = 'tool'
        node.outcome = 'running'
        replay('at goal before terminal status')
        node.outcome = 'aligned and stopped'
        replay('fresh, stopped and confirmed', True)
        for reply in (Trigger.Response(success=False, message='fixture deadline'),
                      Trigger.Response(success=True, message='previous aligned and stopped')):
            try:
                node.accept_status(reply)
            except RuntimeError as error:
                print('Rejected:', error)
            else:
                raise AssertionError(reply.message)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
