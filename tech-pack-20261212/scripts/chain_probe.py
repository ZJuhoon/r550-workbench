#!/usr/bin/env python3
"""Measure the exact cmd_vel sequence and both odometry sources during a direct goal."""
import time

import rclpy
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, ReliabilityPolicy

rclpy.init()
node = rclpy.create_node("r550_chain_probe")
cmd_vx = []
odom_c = {"pose": None, "twist": 0.0}
odom_r = {"pose": None, "twist": 0.0}


def odom_cb(msg):
    p = msg.pose.pose.position
    odom_c["pose"] = (p.x, p.y)
    odom_c["twist"] = msg.twist.twist.linear.x


def raw_cb(msg):
    p = msg.pose.pose.position
    odom_r["pose"] = (p.x, p.y)
    odom_r["twist"] = msg.twist.twist.linear.x


node.create_subscription(Twist, "/cmd_vel", lambda m: cmd_vx.append(m.linear.x),
                         QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
node.create_subscription(Odometry, "/odom_combined", odom_cb,
                         QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
node.create_subscription(Odometry, "/odom", raw_cb,
                         QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))

client = ActionClient(node, NavigateToPose, "navigate_to_pose")
client.wait_for_server(timeout_sec=10.0)
goal = NavigateToPose.Goal()
goal.pose.header.frame_id = "map"
goal.pose.header.stamp = node.get_clock().now().to_msg()
goal.pose.pose.position.x = 0.00
goal.pose.pose.position.y = 1.80
goal.pose.pose.orientation.w = 1.0
fut = client.send_goal_async(goal)
end = time.monotonic() + 8
while not fut.done() and time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.05)
handle = fut.result()
print("accepted:", handle is not None and handle.accepted, flush=True)

start_pose = dict(odom_c)
end = time.monotonic() + 20
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.05)

if handle:
    handle.cancel_goal_async()
time.sleep(0.5)
for _ in range(20):
    rclpy.spin_once(node, timeout_sec=0.05)

n = len(cmd_vx)
zeros = sum(1 for v in cmd_vx if abs(v) < 0.005)
pos = sum(1 for v in cmd_vx if v > 0.005)
print(f"cmd_vel msgs={n} positive={pos} zero={zeros} min={min(cmd_vx) if cmd_vx else 0:.3f} max={max(cmd_vx) if cmd_vx else 0:.3f}")
if odom_c["pose"] and start_pose["pose"]:
    d = ((odom_c["pose"][0] - start_pose["pose"][0]) ** 2 + (odom_c["pose"][1] - start_pose["pose"][1]) ** 2) ** 0.5
    print(f"odom_combined moved={d:.3f} m, twist={odom_c['twist']:.3f}")
print(f"raw /odom twist={odom_r['twist']:.3f}, pose={odom_r['pose']}")
node.destroy_node()
rclpy.shutdown()
