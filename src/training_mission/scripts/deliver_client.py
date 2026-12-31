#!/usr/bin/env python3
"""CLI client for /training/deliver_cargo Action server."""
import argparse
import sys

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from training_mission.action import DeliverCargo


class DeliverClient(Node):
    def __init__(self):
        super().__init__('training_deliver_client')
        self._client = ActionClient(self, DeliverCargo, '/training/deliver_cargo')

    def send(self, categories, allow_partial=False, wait_timeout=10.0):
        if not self._client.wait_for_server(timeout_sec=wait_timeout):
            self.get_logger().error('Action server /training/deliver_cargo unavailable')
            return 2
        goal = DeliverCargo.Goal()
        goal.categories = list(categories)
        goal.allow_partial_success = allow_partial
        future = self._client.send_goal_async(goal, feedback_callback=self._on_feedback)
        rclpy.spin_until_future_complete(self, future)
        handle = future.result()
        if not handle or not handle.accepted:
            self.get_logger().error('Goal rejected by server')
            return 1
        res_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_future)
        res = res_future.result().result
        self.get_logger().info(
            f'Result: success={res.success} state={res.final_state} '
            f'delivered={list(res.delivered)} failed={list(res.failed)} '
            f'elapsed={res.elapsed_s:.1f}s msg={res.message}'
        )
        return 0 if res.success else 1

    def _on_feedback(self, msg):
        fb = msg.feedback
        self.get_logger().info(
            f'[{fb.item_index + 1}/{fb.total_items}] {fb.current_category}: '
            f'{fb.phase} ({fb.elapsed_s:.1f}s)'
        )


def main():
    parser = argparse.ArgumentParser(description='Send cargo delivery queue to /training/deliver_cargo')
    parser.add_argument('categories', nargs='+', choices=('food', 'tool', 'instrument', 'medicine'))
    parser.add_argument('--allow-partial', action='store_true')
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    client = DeliverClient()
    try:
        code = client.send(args.categories, allow_partial=args.allow_partial)
    finally:
        client.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
