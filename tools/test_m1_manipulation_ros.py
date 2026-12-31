"""Jazzy action/service wiring smoke with synthetic feedback, no Gazebo.

In a Jazzy shell, run each case in its own network namespace:
  unshare -Urn bash -c 'ip link set lo up && python3 -B tools/test_m1_manipulation_ros.py'
Repeat with --drop to inject one false→true edge pair while carrying.
"""
import argparse
from contextlib import contextmanager
import os
import socket
from time import monotonic
from types import SimpleNamespace

from m1_manipulation import (
    APPROACH, ARM, CONTACT, LIFT, STOW, WHEELS, Manipulation, Station,
)


@contextmanager
def fixture():
    if {name for _, name in socket.if_nameindex()} != {'lo'}:
        raise RuntimeError('run in a new loopback-only network namespace')
    os.environ.update(ROS_DOMAIN_ID='176', ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
                      RMW_IMPLEMENTATION='rmw_cyclonedds_cpp')
    import rclpy
    from control_msgs.action import FollowJointTrajectory
    from rclpy.action import ActionServer
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool
    from std_srvs.srv import SetBool

    rclpy.init(args=[])
    executor = SingleThreadedExecutor()
    nodes = []

    def node(name, sim=False):
        n = rclpy.create_node(name, parameter_overrides=[Parameter('use_sim_time', value=sim)])
        executor.add_node(n)
        nodes.append(n)
        return n

    clock = node('ros_gz_bridge').create_publisher(Clock, '/clock', 10)
    joint = node('joint_state_broadcaster').create_publisher(JointState, '/joint_states', 10)
    suction = node('training_suction')
    seal = suction.create_publisher(Bool, '/suction/sealed',
                                    QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    goals, switches, stops = [], [], []

    def switch(request, response):
        if request.data != bool(switches and switches[-1]):
            seal.publish(Bool(data=request.data))
        switches.append(request.data)
        response.success = True
        return response

    def execute(handle):
        goals.append(tuple(handle.request.trajectory.points[0].positions))
        handle.succeed()
        return FollowJointTrajectory.Result(error_code=0)

    suction.create_service(SetBool, '/suction/set', switch)
    server = ActionServer(node('arm_controller'), FollowJointTrajectory,
                          '/arm_controller/follow_joint_trajectory', execute)
    try:
        yield SimpleNamespace(executor=executor, node=node, joint=joint, clock=clock,
                              seal=seal, goals=goals, switches=switches, stops=stops)
    finally:
        server.destroy()
        executor.shutdown()
        for n in nodes:
            n.destroy_node()
        rclpy.shutdown()


def run(f, drop):
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool

    goals, switches, stops = f.goals, f.switches, f.stops
    arm = Manipulation(f.node('m1_arm_test', True), stops.append, lambda *a, **kw: None,
                       execute=True)
    f.seal.publish(Bool(data=False))
    deadline = monotonic()+5
    stamp = 10**9

    def advance():
        nonlocal stamp
        if monotonic() > deadline:
            raise TimeoutError((arm.stage, arm.fault_reason))
        stamp += 10_000_000
        tick = Clock()
        tick.clock.sec, tick.clock.nanosec = divmod(stamp, 10**9)
        f.clock.publish(tick)
        feedback = JointState(name=list(ARM+WHEELS), velocity=[0.]*8,
                              position=list(goals[-1] if goals else STOW)+[0.]*4)
        feedback.header.stamp = tick.clock
        f.joint.publish(feedback)
        until = monotonic()+.01
        while monotonic() < until:
            f.executor.spin_once(timeout_sec=.001)
        arm.tick()

    while not arm.ready():
        advance()
    arm.start_pick(Station(arm._now(), (.855, .5, 0.), 0., (.445, 0., 0.)))
    while arm.stage != 'carrying':
        advance()
    assert goals == [APPROACH, CONTACT, LIFT] and switches == [False, True]
    if drop:
        f.seal.publish(Bool(data=False))
        f.seal.publish(Bool(data=True))
        advance()
        assert stops == ['unexpected_seal_or_payload_loss'] and arm.stage == 'fault'
        assert arm.release_ns is None and len(goals) == 3 and len(switches) == 2
    else:
        arm.start_place(Station(arm._now(), (4.405, .45, 0.), 0.))
        while arm.stage != 'retracted':
            advance()
        assert not stops and arm.release_ns > 0
        assert goals[3:] == [CONTACT, APPROACH] and switches == [False, True, False]
    print('synthetic ROS feedback:', arm.stage, len(goals), 'goals', switches, stops)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drop', action='store_true')
    args = parser.parse_args()
    with fixture() as graph:
        run(graph, args.drop)
