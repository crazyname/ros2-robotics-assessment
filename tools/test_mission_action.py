#!/usr/bin/env python3
"""Integration test for M4 /training/deliver_cargo ROS 2 Action server."""
import os
import signal
import subprocess
import sys
import time


def main():
    env = os.environ.copy()
    env['ROS_DOMAIN_ID'] = '118'
    env['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    env['RMW_IMPLEMENTATION'] = 'rmw_cyclonedds_cpp'

    server = subprocess.Popen(
        ['ros2', 'run', 'training_mission', 'mission_server.py',
         '--ros-args', '-p', 'dry_run:=true'],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        time.sleep(2.0)
        # 1. Multi-item 4-class queue via ROS 2 Action
        r1 = subprocess.run(
            ['ros2', 'run', 'training_mission', 'deliver_client.py',
             'food', 'tool', 'instrument', 'medicine'],
            env=env, capture_output=True, text=True, timeout=20.0,
        )
        print('=== 4-ITEM ACTION QUEUE ===')
        print(r1.stdout + r1.stderr)
        assert r1.returncode == 0, f'4-item queue failed: {r1.returncode}'
        assert "success=True state=SUCCEEDED delivered=['food', 'tool', 'instrument', 'medicine']" in (r1.stdout + r1.stderr)

        # 2. Duplicate-category rejection test
        r2 = subprocess.run(
            ['ros2', 'run', 'training_mission', 'deliver_client.py', 'tool', 'tool'],
            env=env, capture_output=True, text=True, timeout=15.0,
        )
        print('=== DUPLICATE REJECTION ===')
        print(r2.stdout + r2.stderr)
        assert r2.returncode == 1, f'duplicate goal should be rejected, got {r2.returncode}'

        # 3. Cancel service availability test
        r3 = subprocess.run(
            ['ros2', 'service', 'call', '/training/mission/cancel', 'std_srvs/srv/Trigger', '{}'],
            env=env, capture_output=True, text=True, timeout=15.0,
        )
        print('=== CANCEL SERVICE ===')
        print(r3.stdout + r3.stderr)
        assert r3.returncode == 0 and 'success=True' in r3.stdout

        print('M4_ACTION_INTEGRATION_PASS')
    finally:
        try:
            os.killpg(server.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        server.wait(timeout=5.0)


if __name__ == '__main__':
    main()
