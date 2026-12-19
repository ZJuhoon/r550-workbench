#!/usr/bin/env python3
"""Drive the Gazebo workbench simulation and report odometry delta."""

from __future__ import annotations

import argparse
import json
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--linear", type=float, default=0.0)
    parser.add_argument("--angular", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=1.0)
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("r550_workbench_sim_drive")
    publisher = node.create_publisher(Twist, "/demo/cmd_vel", 10)
    latest = {"pose": None}

    def on_odom(message: Odometry) -> None:
        pose = message.pose.pose
        q = pose.orientation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        latest["pose"] = (pose.position.x, pose.position.y, yaw)

    node.create_subscription(Odometry, "/demo/odom", on_odom, 10)
    deadline = time.monotonic() + 4.0
    while latest["pose"] is None and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    if latest["pose"] is None:
        print("SIM_ODOM_TIMEOUT")
        node.destroy_node()
        rclpy.shutdown()
        return 2

    start = latest["pose"]
    command = Twist()
    command.linear.x = args.linear
    command.angular.z = args.angular
    started = time.monotonic()
    while time.monotonic() - started < args.seconds:
        publisher.publish(command)
        rclpy.spin_once(node, timeout_sec=0.05)
        time.sleep(0.05)
    publisher.publish(Twist())
    stop_deadline = time.monotonic() + 1.0
    while time.monotonic() < stop_deadline:
        rclpy.spin_once(node, timeout_sec=0.05)

    end = latest["pose"]
    delta = math.dist(start[:2], end[:2])
    print(
        json.dumps(
            {
                "start": [round(v, 4) for v in start],
                "end": [round(v, 4) for v in end],
                "translation_delta_m": round(delta, 4),
                "yaw_delta_rad": round(end[2] - start[2], 4),
            }
        )
    )
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
