#!/usr/bin/env python3
"""Record /cmd_vel_nav, /cmd_vel, /odom_combined continuously while a goal runs."""
import math
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy

rclpy.init()
node = rclpy.create_node("r550_goal_recorder")

state = {"nav": 0, "cmd": 0, "nav_last": (0.0, 0.0), "cmd_last": (0.0, 0.0), "odom": None, "odom0": None}


def nav_cb(msg):
    state["nav"] += 1
    state["nav_last"] = (msg.linear.x, msg.angular.z)


def cmd_cb(msg):
    state["cmd"] += 1
    state["cmd_last"] = (msg.linear.x, msg.angular.z)


def odom_cb(msg):
    p = msg.pose.pose.position
    state["odom"] = (p.x, p.y)
    if state["odom0"] is None:
        state["odom0"] = (p.x, p.y)


node.create_subscription(Twist, "/cmd_vel_nav", nav_cb, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
node.create_subscription(Twist, "/cmd_vel", cmd_cb, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
node.create_subscription(Odometry, "/odom_combined", odom_cb, QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))

start = time.monotonic()
last_print = 0.0
duration = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0

while time.monotonic() - start < duration:
    rclpy.spin_once(node, timeout_sec=0.05)
    now = time.monotonic() - start
    if now - last_print >= 1.0:
        last_print = now
        odom = state["odom"]
        moved = math.hypot(odom[0] - state["odom0"][0], odom[1] - state["odom0"][1]) if odom and state["odom0"] else 0.0
        print(
            f"t={now:5.1f}s nav={state['nav']:4d} nav_last=(vx {state['nav_last'][0]:+.3f}, wz {state['nav_last'][1]:+.3f}) "
            f"cmd={state['cmd']:4d} cmd_last=(vx {state['cmd_last'][0]:+.3f}, wz {state['cmd_last'][1]:+.3f}) "
            f"odom=({odom[0]:+.3f}, {odom[1]:+.3f}) moved={moved:.3f}m" if odom else
            f"t={now:5.1f}s nav={state['nav']:4d} cmd={state['cmd']:4d} odom=none",
            flush=True,
        )

print("SUMMARY:", state["nav"], "nav msgs,", state["cmd"], "cmd msgs", flush=True)
node.destroy_node()
rclpy.shutdown()
