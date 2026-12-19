#!/usr/bin/env python3
"""Retry NavigateToPose until accepted (nav2 activation race), then record motion."""
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, ReliabilityPolicy

GOAL_X = 0.00
GOAL_Y = 1.80

rclpy.init()
node = rclpy.create_node("r550_direct_goal2")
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
node.create_subscription(Odometry, "/odom_combined", odom_cb,
                         QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))

client = ActionClient(node, NavigateToPose, "navigate_to_pose")
client.wait_for_server(timeout_sec=15.0)

handle = None
for attempt in range(20):
    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = "map"
    goal.pose.header.stamp = node.get_clock().now().to_msg()
    goal.pose.pose.position.x = GOAL_X
    goal.pose.pose.position.y = GOAL_Y
    goal.pose.pose.orientation.w = 1.0
    future = client.send_goal_async(goal)
    end = time.monotonic() + 3.0
    while not future.done() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    if future.done() and future.result() is not None and future.result().accepted:
        handle = future.result()
        print(f"goal accepted on attempt {attempt + 1}", flush=True)
        break
    print(f"  attempt {attempt + 1}: rejected", flush=True)
    time.sleep(1.0)

if handle is None:
    print("RESULT: goal never accepted")
    rclpy.shutdown()
    raise SystemExit(1)

end = time.monotonic() + 40.0
last = 0.0
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.05)
    now = time.monotonic()
    if now - last >= 2.0 and state["odom"] and state["odom0"]:
        last = now
        moved = math.hypot(state["odom"][0] - state["odom0"][0], state["odom"][1] - state["odom0"][1])
        print(f"t={now - end + 40:5.1f} nav={state['nav']:4d} nav_vx={state['nav_last'][0]:+.3f} "
              f"cmd={state['cmd']:4d} cmd_vx={state['cmd_last'][0]:+.3f} moved={moved:.3f}m", flush=True)

handle.cancel_goal_async()
odom = state["odom"]
moved = math.hypot(odom[0] - state["odom0"][0], odom[1] - state["odom0"][1]) if odom else 0.0
print(f"RESULT: nav_msgs={state['nav']} cmd_msgs={state['cmd']} moved={moved:.3f}m")
print("VERDICT:", "nav2 commanded motion" if state["nav"] > 0 else "nav2 never published /cmd_vel_nav")
node.destroy_node()
rclpy.shutdown()
