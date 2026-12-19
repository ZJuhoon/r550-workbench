#!/usr/bin/env python3
"""Execute one Nav2 in-place spin for the R550 search workflow."""

from __future__ import annotations

import argparse
import math

import rclpy
from action_msgs.msg import GoalStatus
from nav2_msgs.action import Spin
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data


def yaw_from_odometry(message: Odometry) -> float:
    orientation = message.pose.pose.orientation
    return math.atan2(
        2.0 * (orientation.w * orientation.z + orientation.x * orientation.y),
        1.0 - 2.0 * (orientation.y * orientation.y + orientation.z * orientation.z),
    )


def angle_delta(first: float, second: float) -> float:
    return abs(math.atan2(math.sin(second - first), math.cos(second - first)))


def main() -> int:
    parser = argparse.ArgumentParser(description="R550 原地旋转观察")
    parser.add_argument("--yaw-deg", type=float, default=360.0)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument(
        "--stall-timeout",
        type=float,
        default=5.0,
        help="连续无角位移时提前取消，避免被 StopZone 挡住后空等",
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if not 45.0 <= args.yaw_deg <= 720.0:
        parser.error("旋转角度必须在 45 到 720 度之间")
    if not 15 <= args.timeout <= 180:
        parser.error("旋转超时必须在 15 到 180 秒之间")
    if not 2.0 <= args.stall_timeout <= 20.0:
        parser.error("失速检测时间必须在 2 到 20 秒之间")

    target_yaw = math.radians(args.yaw_deg)
    print(
        f"SPIN_SCAN_TARGET yaw_deg={args.yaw_deg:.1f} "
        f"timeout={args.timeout}",
        flush=True,
    )
    if not args.execute:
        print("SPIN_SCAN_PREVIEW_ONLY", flush=True)
        return 0

    rclpy.init()
    node = rclpy.create_node("r550_spin_scan")
    goal_handle = None
    latest = {"stamp": 0.0, "yaw": 0.0}

    def on_odometry(message: Odometry) -> None:
        import time

        latest["stamp"] = time.monotonic()
        latest["yaw"] = yaw_from_odometry(message)

    node.create_subscription(
        Odometry,
        "/odom_combined",
        on_odometry,
        qos_profile_sensor_data,
    )
    try:
        client = ActionClient(node, Spin, "/spin")
        if not client.wait_for_server(timeout_sec=10.0):
            print("SPIN_SCAN_FAILED no_nav2_spin_server", flush=True)
            return 2

        goal = Spin.Goal()
        goal.target_yaw = target_yaw
        goal.time_allowance.sec = args.timeout

        send_future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, send_future, timeout_sec=10.0)
        if not send_future.done():
            print("SPIN_SCAN_FAILED goal_send_timeout", flush=True)
            return 3
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            print("SPIN_SCAN_FAILED rejected", flush=True)
            return 4

        print("SPIN_SCAN_ACCEPTED", flush=True)
        result_future = goal_handle.get_result_async()
        import time

        started = time.monotonic()
        deadline = started + args.timeout + 8.0
        last_yaw = None
        last_progress = started
        while not result_future.done() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            now = time.monotonic()
            if now - latest["stamp"] > 1.5:
                continue
            current_yaw = float(latest["yaw"])
            if last_yaw is None:
                last_yaw = current_yaw
                last_progress = now
                continue
            if angle_delta(last_yaw, current_yaw) >= math.radians(0.8):
                last_yaw = current_yaw
                last_progress = now
            if now - last_progress >= args.stall_timeout:
                print(
                    "SPIN_SCAN_STALLED collision_or_controller_blocked",
                    flush=True,
                )
                cancel_future = goal_handle.cancel_goal_async()
                rclpy.spin_until_future_complete(
                    node,
                    cancel_future,
                    timeout_sec=5.0,
                )
                return 7
        if not result_future.done():
            print("SPIN_SCAN_TIMEOUT canceling", flush=True)
            cancel_future = goal_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(node, cancel_future, timeout_sec=5.0)
            return 5

        result = result_future.result()
        if result is not None and result.status == GoalStatus.STATUS_SUCCEEDED:
            print("SPIN_SCAN_SUCCESS", flush=True)
            return 0
        status = getattr(result, "status", None)
        print(f"SPIN_SCAN_FAILED status={status}", flush=True)
        return 6
    except KeyboardInterrupt:
        if goal_handle is not None:
            cancel_future = goal_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(node, cancel_future, timeout_sec=3.0)
        print("SPIN_SCAN_CANCELED", flush=True)
        return 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
