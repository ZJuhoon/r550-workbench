#!/usr/bin/env python3
"""One-shot R550 status probe with concurrent ROS subscriptions."""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, PointCloud2
from tf2_ros import Buffer, TransformListener


def process_cmdlines() -> list[str]:
    result: list[str] = []
    for path in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            result.append(
                Path(path).read_bytes().replace(b"\x00", b" ").decode(
                    "utf-8", errors="replace"
                )
            )
        except OSError:
            continue
    return result


def build_payload(
    state: dict[str, float],
    localization_tf: bool,
) -> dict[str, object]:
    now = time.monotonic()
    cmdlines = process_cmdlines()

    def running(*needles: str) -> bool:
        return any(all(needle in line for needle in needles) for line in cmdlines)

    def fresh(key: str, max_age: float = 1.5) -> bool:
        return state.get(key, 0.0) > 0 and now - state[key] <= max_age

    scan_alive = fresh("scan")
    depth_obstacles_alive = fresh("depth_obstacles", 1.0)
    odom_alive = fresh("odom")
    amcl_pose_alive = fresh("amcl_pose", 2.5) or localization_tf
    return {
        "connected": True,
        "host": "wheeltec",
        "camera": running("astra_camera_node"),
        "republish": running("image_transport", "republish")
        or running("jpeg_sender.py"),
        "base": running("wheeltec_robot_node"),
        "lidar": running("lslidar_driver_node"),
        "depth_filter": running("r550_depth_obstacle_filter.py"),
        "model": running("robot_state_publisher"),
        "map": running("map_server"),
        "amcl": running("amcl"),
        "field_run": running("field_run.py"),
        "remote_yolo": running("r550_yolo_"),
        "controller": running("controller_server"),
        "planner": running("planner_server"),
        "bt": running("bt_navigator"),
        "collision": running("collision_monitor"),
        "scan_alive": scan_alive,
        "depth_obstacles_alive": depth_obstacles_alive,
        "amcl_pose_alive": amcl_pose_alive,
        "localization_tf_alive": localization_tf,
        "odom_alive": odom_alive,
        "nav2_ready": all(
            running(name)
            for name in ("controller_server", "planner_server", "bt_navigator")
        ),
        "collision_alive": running("collision_monitor"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--interval", type=float, default=0.5)
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("r550_workbench_status_probe")
    state = {
        "scan": 0.0,
        "depth_obstacles": 0.0,
        "amcl_pose": 0.0,
        "odom": 0.0,
    }
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)

    def mark(key: str):
        return lambda _msg: state.__setitem__(key, time.monotonic())

    node.create_subscription(
        LaserScan,
        "/scan",
        mark("scan"),
        10,
    )
    node.create_subscription(
        PointCloud2,
        "/r550/depth_obstacles",
        mark("depth_obstacles"),
        qos_profile_sensor_data,
    )
    node.create_subscription(
        PoseWithCovarianceStamped,
        "/amcl_pose",
        mark("amcl_pose"),
        10,
    )
    node.create_subscription(
        Odometry,
        "/odom_combined",
        mark("odom"),
        10,
    )

    def localization_tf_alive() -> bool:
        try:
            transform = tf_buffer.lookup_transform("map", "base_footprint", Time())
            age = abs(
                (
                    node.get_clock().now()
                    - Time.from_msg(transform.header.stamp)
                ).nanoseconds
            ) / 1e9
            return age <= 2.0
        except Exception:
            return False

    if args.stream:
        next_emit = 0.0
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            now = time.monotonic()
            if now >= next_emit:
                payload = build_payload(state, localization_tf_alive())
                print(
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                    flush=True,
                )
                next_emit = now + max(0.2, args.interval)
    else:
        deadline = time.monotonic() + 4.0
        localization_tf = False
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.08)
            localization_tf = localization_tf_alive()
            if state["scan"] and state["odom"] and localization_tf:
                break
        print(
            json.dumps(
                build_payload(state, localization_tf),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            flush=True,
        )
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
