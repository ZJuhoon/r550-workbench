#!/usr/bin/env python3
"""Print the minimum range per 45-degree sector of /scan."""
import math
import time

import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan

rclpy.init()
node = rclpy.create_node("scan_sector_probe")
qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
box = {}


def on_scan(msg):
    box["m"] = msg


node.create_subscription(LaserScan, "/scan", on_scan, qos)
deadline = time.monotonic() + 5.0
while time.monotonic() < deadline and "m" not in box:
    rclpy.spin_once(node, timeout_sec=0.1)

if "m" not in box:
    print("no scan")
else:
    msg = box["m"]
    sectors = [[math.inf, 0] for _ in range(8)]
    for i, r in enumerate(msg.ranges):
        if not math.isfinite(r) or r < msg.range_min:
            continue
        a = (msg.angle_min + i * msg.angle_increment) % (2 * math.pi)
        s = int(a / (math.pi / 4)) % 8
        if r < sectors[s][0]:
            sectors[s][0] = r
        sectors[s][1] += 1
    names = ["0-45", "45-90", "90-135", "135-180", "180-225", "225-270", "270-315", "315-360"]
    total = sum(1 for r in msg.ranges if math.isfinite(r))
    print(f"range_min={msg.range_min} range_max={msg.range_max} finite={total}")
    for name, (mn, cnt) in zip(names, sectors):
        print(f"  sector {name:8s} min_range={mn:6.3f} m   points={cnt}")
    near = sorted(r for r in msg.ranges if math.isfinite(r) and r < 0.5)
    print("points < 0.5 m:", len(near), "| smallest:", [round(v, 3) for v in near[:8]])

node.destroy_node()
rclpy.shutdown()
