"""Jazzy wiring test with synthetic sensors. Run in a loopback-only namespace.

  unshare -Urn bash -c 'ip link set lo up && python3 -B tools/test_m1_mission_ros.py'

Repeat with --cancel for a Trigger cancellation during the first loaded turn.
No Gazebo, real driver, camera or velocity publisher. This tests dispatch and
timing, not physical motion or correct placement.
"""
import argparse
import json
from time import monotonic, monotonic_ns

from m1_carry import CarryAdvice
from m1_manipulation import APPROACH, ARM, CONTACT, LIFT, STOW, WHEELS, Station
from m1_mission_base import Fix, MissionBase, ZERO
from m1_navigation import calibration_center
from p12_plan import config


class Approach:
    """Start 2 mm short of the test pickup and request one velocity step."""
    def update(self, pose, stamp_ns, *, stopped):
        if pose[0] < .854:
            return CarryAdvice(0, False, v=.02)
        return CarryAdvice(0, False, request_stop=True, arrived=stopped)


def run(f, cancel):
    from geometry_msgs.msg import TwistStamped
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool, String
    from std_srvs.srv import Trigger

    from m1_mission_ros import LIMITED, MissionBridge

    node = f.node('m1_mission_test', True)
    output = f.node('base_controller').create_publisher(TwistStamped, LIMITED, 10)
    observer = f.node('mission_observer')
    statuses = []
    observer.create_subscription(String, '/m1/mission/status',
                                 lambda msg: statuses.append(json.loads(msg.data)), 10)
    client = observer.create_client(Trigger, '/m1/mission/cancel')
    pose, command, wheels = (.853, .5, 0.), ZERO, [0.]*4
    stamp, receipt = 10**9, monotonic_ns()
    deadline = monotonic()+60

    def now():
        return node.get_clock().now().nanoseconds

    def write(v, w):
        nonlocal command
        command = v, w

    def read():
        return Fix(stamp, receipt, pose, command == ZERO and bridge.window.ready(now(), stamp))

    def station(label, loaded, fix):
        return Station(fix.stamp_ns, fix.pose, 0., None if loaded else (.445, 0., 0.))

    def spin_until(done):
        while not done():
            if monotonic() >= deadline:
                raise TimeoutError(bridge.tree.summary())
            f.executor.spin_once(timeout_sec=.002)

    def advance():
        nonlocal stamp, receipt, pose, wheels
        stamp += 100_000_000
        pose = calibration_center(pose, *command, .1)
        v, w = command
        rates = [(v+sign*.15*w)/.07 for sign in (-1, -1, 1, 1)]
        wheels = [q+.1*dq for q, dq in zip(wheels, rates)]
        clock = Clock()
        clock.clock.sec, clock.clock.nanosec = divmod(stamp, 10**9)
        receipt = monotonic_ns()
        f.clock.publish(clock)
        spin_until(lambda: now() == stamp)
        msg = JointState(name=list(ARM+WHEELS), velocity=[0.]*4+rates,
                         position=list(f.goals[-1] if f.goals else STOW)+wheels)
        msg.header.stamp = clock.clock
        f.joint.publish(msg)
        out = TwistStamped()
        out.header.stamp = clock.clock
        out.twist.linear.x, out.twist.angular.z = command
        output.publish(out)
        spin_until(lambda: bridge.tree.outcome or (bridge.arm.stamp == stamp
                   and (not bridge.started or bridge.tree.now == stamp)))

    def record(event, **data):
        if event in ('mission_phase', 'mission_result', 'mission_base_arrived'):
            print(event, data)

    base = MissionBase(now=now, read=read, pickup=lambda _: Approach(), station=station,
                       permit=lambda label, loaded, *_: bridge.arm.sealed is loaded,
                       write=write, record=record)
    bridge = MissionBridge(node, config(), 'tool', base, record, execute=True)
    try:
        f.seal.publish(Bool(data=False))
        while not bridge.arm.ready() or not client.service_is_ready():
            advance()
        bridge.start()
        while not bridge.tree.outcome:
            advance()
            if cancel and base.loaded and command != ZERO:
                future = client.call_async(Trigger.Request())
                spin_until(future.done)
                assert future.result().success
        result = bridge.tree.summary()
        spin_until(lambda: statuses and statuses[-1]['outcome'] == result['outcome'])
        assert not node.count_publishers('/base_controller/cmd_vel') and command == ZERO
        assert not result['mission_complete']
        if cancel:
            assert result['outcome'] == 'CANCELLED' and result['release_ns'] is None
            assert f.switches == [False, True] and f.goals == [APPROACH, CONTACT, LIFT]
        else:
            assert result['outcome'] == 'RELEASED_PENDING_AUDIT' and base.crossed
            assert result['started_ns'] < result['release_ns'] < now()
            assert f.switches == [False, True, False]
            assert f.goals == [APPROACH, CONTACT, LIFT, CONTACT, APPROACH]
    finally:
        bridge.close()


if __name__ == '__main__':
    from test_m1_manipulation_ros import fixture

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cancel', action='store_true')
    args = parser.parse_args()
    with fixture() as graph:
        run(graph, args.cancel)
