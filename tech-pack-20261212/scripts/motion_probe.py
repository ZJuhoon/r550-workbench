#!/usr/bin/env python3
"""Minimal closed-loop motion test.

Publishes /cmd_vel at 0.05 m/s for 1.5 s (about 7 cm) while recording
/cmd_vel_nav, /cmd_vel and /odom_combined. Prints evidence to tell apart
"controller did not command" from "base did not execute".
"""
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy

VX = 0.05
DURATION = 1.5

rclpy.init()
node = rclpy.create_node("r550_motion_probe")

records = {"nav": [], "cmd": [], "odom": None}


def nav_cb(msg):
    records["nav"].append((time.monotonic(), msg.linear.x, msg.angular.z))


def cmd_cb(msg):
    records["cmd"].append((time.monotonic(), msg.linear.x, msg.angular.z))


def odom_cb(msg):
    p = msg.pose.pose.position
    records["odom"] = (p.x, p.y)


node.create_subscription(Twist, "/cmd_vel_nav", nav_cb, QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE))
node.create_subscription(Twist, "/cmd_vel", cmd_cb, QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE))
node.create_subscription(Odometry, "/odom_combined", odom_cb, QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))

pub = node.create_publisher(Twist, "/cmd_vel", QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))


def spin_for(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)


print("baseline: collecting odom for 2 s")
spin_for(2.0)
before = records["odom"]
print("odom before:", before)

print(f"nudge: vx={VX} m/s for {DURATION}s")
end = time.monotonic() + DURATION
while time.monotonic() < end:
    msg = Twist()
    msg.linear.x = VX
    pub.publish(msg)
    rclpy.spin_once(node, timeout_sec=0.05)

stop = Twist()
for _ in range(10):
    pub.publish(stop)
    rclpy.spin_once(node, timeout_sec=0.02)

print("settling 2 s")
spin_for(2.0)
after = records["odom"]
print("odom after:", after)

nav = records["nav"]
cmd = records["cmd"]
print(f"/cmd_vel_nav messages: {len(nav)}")
if nav:
    print(f"   vx min/max: {min(v[1] for v in nav):.3f}/{max(v[1] for v in nav):.3f}")
print(f"/cmd_vel messages: {len(cmd)}")
if cmd:
    print(f"   vx min/max: {min(v[1] for v in cmd):.3f}/{max(v[1] for v in cmd):.3f}")

if before and after:
    delta = math.hypot(after[0] - before[0], after[1] - before[1])
    print(f"ODOM MOVE: {delta:.4f} m")
    print("VERDICT:", "base executed" if delta > 0.01 else "base did NOT move")

node.destroy_node()
rclpy.shutdown()
