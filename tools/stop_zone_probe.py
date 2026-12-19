#!/usr/bin/env python3
"""Sample /scan and /r550/depth_obstacles and count points inside the stop zone."""
import math
import time

import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2
import tf2_ros
from rclpy.time import Time

STOP = (-0.28, 0.80, 0.22)  # rear, front, half width

rclpy.init()
node = rclpy.create_node("stop_zone_probe")
tf_buffer = tf2_ros.Buffer()
tf2_ros.TransformListener(tf_buffer, node)
qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)

scan_msg = {}
cloud_msg = {}


def on_scan(msg):
    scan_msg["m"] = msg


def on_cloud(msg):
    cloud_msg["m"] = msg


node.create_subscription(LaserScan, "/scan", on_scan, qos)
node.create_subscription(PointCloud2, "/r550/depth_obstacles", on_cloud, qos)

deadline = time.monotonic() + 6.0
while time.monotonic() < deadline:
    rclpy.spin_once(node, timeout_sec=0.1)

print("scan received:", "m" in scan_msg, "| depth received:", "m" in cloud_msg)

if "m" in scan_msg:
    msg = scan_msg["m"]
    hits = []
    for i, r in enumerate(msg.ranges):
        if not math.isfinite(r) or r < msg.range_min or r > msg.range_max:
            continue
        a = msg.angle_min + i * msg.angle_increment
        x, y = r * math.cos(a), r * math.sin(a)
        if STOP[0] <= x <= STOP[1] and abs(y) <= STOP[2]:
            hits.append((round(x, 2), round(y, 2), round(r, 3)))
    print(f"scan points inside stop zone: {len(hits)}")
    for h in hits[:10]:
        print("   ", h)

if "m" in cloud_msg:
    msg = cloud_msg["m"]
    try:
        tf = tf_buffer.lookup_transform("base_footprint", msg.header.frame_id,
                                        Time.from_msg(msg.header.stamp), timeout=None)
        has_tf = True
    except Exception as exc:
        print("depth TF lookup failed:", exc)
        has_tf = False
    pts = list(point_cloud2.read_points(msg, skip_nans=True))
    inside = [p for p in pts if STOP[0] <= float(p[0]) <= STOP[1] and abs(float(p[1])) <= STOP[2]]
    print(f"depth points total: {len(pts)}, inside stop zone (frame {msg.header.frame_id}): {len(inside)}")
    for p in inside[:10]:
        print("   ", tuple(round(float(v), 2) for v in p[:3]))

node.destroy_node()
rclpy.shutdown()
