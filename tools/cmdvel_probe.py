#!/usr/bin/env python3
"""Record /cmd_vel_nav and /cmd_vel while a short test runs."""
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.qos import QoSProfile, ReliabilityPolicy

rclpy.init()
node = rclpy.create_node("cmdvel_probe")
qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
stats = {"nav": [], "cmd": []}


def mk(key):
    def cb(msg):
        stats[key].append((round(time.monotonic(), 2), round(msg.linear.x, 3), round(msg.angular.z, 3)))
    return cb


node.create_subscription(Twist, "/cmd_vel_nav", mk("nav"), qos)
node.create_subscription(Twist, "/cmd_vel", mk("cmd"), qos)

end = time.monotonic() + 30
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.1)

for key in ("nav", "cmd"):
    arr = stats[key]
    print(f"{key}: messages={len(arr)}")
    if arr:
        vx = [a[1] for a in arr]
        wz = [a[2] for a in arr]
        print(f"   vx min/max = {min(vx):.3f}/{max(vx):.3f}   wz min/max = {min(wz):.3f}/{max(wz):.3f}")
        print("   first:", arr[0], " last:", arr[-1])
    else:
        print("   (none)")

node.destroy_node()
rclpy.shutdown()
