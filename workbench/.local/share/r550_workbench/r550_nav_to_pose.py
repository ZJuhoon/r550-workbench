#!/usr/bin/env python3
"""R550 ROS2 Nav2 导航客户端。默认仅预览，不发送目标。"""

import argparse
import copy
import math
import time

import rclpy
from rclpy.action import ActionClient
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


def main():
    parser = argparse.ArgumentParser(description="R550 导航目标控制")
    parser.add_argument("--x", type=float, required=True)
    parser.add_argument("--y", type=float, required=True)
    parser.add_argument("--yaw", type=float, default=0.0,
                        help="朝向角度，单位为度")
    parser.add_argument("--execute", action="store_true",
                        help="实际发送导航目标")
    parser.add_argument("--nav-timeout", type=int, default=180, help="导航超时秒数")
    args = parser.parse_args()
    if not 30 <= args.nav_timeout <= 900:
        parser.error("导航超时必须在30到900秒之间")

    if not all(math.isfinite(v) for v in
               (args.x, args.y, args.yaw)):
        parser.error("坐标和角度必须是有限数字")

    print(f"导航目标：x={args.x}, y={args.y}, "
          f"朝向={args.yaw}度")

    if not args.execute:
        print("当前为预览模式，未连接小车，未发送导航指令。")
        return

    rclpy.init()
    node = rclpy.create_node("r550_nav_client")
    goal_handle = None
    latest = {}
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)
    node.create_subscription(
        LaserScan,
        "/scan",
        lambda msg: latest.__setitem__("scan", (time.monotonic(), msg)),
        qos_profile_sensor_data,
    )
    node.create_subscription(
        Odometry,
        "/odom_combined",
        lambda msg: latest.__setitem__("odom", (time.monotonic(), msg)),
        qos_profile_sensor_data,
    )
    node.create_subscription(
        PoseWithCovarianceStamped,
        "/amcl_pose",
        lambda msg: latest.__setitem__("pose", (time.monotonic(), msg)),
        10,
    )

    def wait_until(condition, timeout, message):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if condition():
                return True
        raise RuntimeError(message)

    def control_chain_ready():
        subscribers = {
            item.node_name
            for item in node.get_subscriptions_info_by_topic("/cmd_vel")
        }
        publishers = {
            item.node_name
            for item in node.get_publishers_info_by_topic("/cmd_vel")
        }
        upstream = {
            item.node_name
            for item in node.get_publishers_info_by_topic("/cmd_vel_nav")
        }
        return (
            "wheeltec_robot" in subscribers
            and publishers == {"collision_monitor"}
            and upstream == {"controller_server", "behavior_server"}
        )

    def pose_now():
        now = time.monotonic()
        if any(
            key not in latest or now - latest[key][0] > 1.5
            for key in ("scan", "odom", "pose")
        ):
            return None
        try:
            transform = tf_buffer.lookup_transform(
                "map",
                "base_footprint",
                Time(),
            )
        except Exception:
            return None
        translation = transform.transform.translation
        rotation = transform.transform.rotation
        yaw = math.atan2(
            2.0 * (rotation.w * rotation.z + rotation.x * rotation.y),
            1.0 - 2.0 * (rotation.y * rotation.y + rotation.z * rotation.z),
        )
        return translation.x, translation.y, yaw

    try:
        client = ActionClient(node, NavigateToPose, "/navigate_to_pose")
        planner = ActionClient(node, ComputePathToPose, "/compute_path_to_pose")

        print("正在等待小车 Nav2 导航服务……")

        if not client.wait_for_server(timeout_sec=10.0) or not planner.wait_for_server(
            timeout_sec=10.0
        ):
            print("未找到 Nav2 导航服务，请检查小车连接。")
            raise SystemExit(2)
        if not wait_until(control_chain_ready, 8.0, "速度安全链不完整"):
            raise SystemExit(2)
        if not wait_until(lambda: pose_now() is not None, 12.0, "定位或传感器未就绪"):
            raise SystemExit(2)

        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = node.get_clock().now().to_msg()

        goal.pose.pose.position.x = args.x
        goal.pose.pose.position.y = args.y

        angle = math.radians(args.yaw)
        goal.pose.pose.orientation.z = math.sin(angle / 2)
        goal.pose.pose.orientation.w = math.cos(angle / 2)

        request = ComputePathToPose.Goal()
        request.goal = copy.deepcopy(goal.pose)
        request.goal.header.stamp = node.get_clock().now().to_msg()
        request.use_start = False
        plan_handle = planner.send_goal_async(request)
        if not wait_until(plan_handle.done, 4.0, "路径规划器未应答"):
            raise SystemExit(5)
        accepted = plan_handle.result()
        if accepted is None or not accepted.accepted:
            print("路径规划器未接受目标，未发车。", flush=True)
            raise SystemExit(5)
        plan_result_future = accepted.get_result_async()
        if not wait_until(plan_result_future.done, 9.0, "路径规划超时"):
            raise SystemExit(5)
        plan_result = plan_result_future.result()
        if (
            plan_result is None
            or plan_result.status != GoalStatus.STATUS_SUCCEEDED
            or not plan_result.result.path.poses
        ):
            print("目标不可达、位于障碍内或需要穿过未知区，未发车。", flush=True)
            raise SystemExit(5)
        path = plan_result.result.path.poses
        path_length = sum(
            math.hypot(
                second.pose.position.x - first.pose.position.x,
                second.pose.position.y - first.pose.position.y,
            )
            for first, second in zip(path, path[1:])
        )
        if path_length > 15.0:
            print(f"规划路径 {path_length:.2f} m 超过单任务安全上限。", flush=True)
            raise SystemExit(5)
        if not control_chain_ready() or pose_now() is None:
            print("预检后安全链路失效，未发车。", flush=True)
            raise SystemExit(5)
        print(f"路径预检通过，规划长度 {path_length:.2f} m。", flush=True)

        future = client.send_goal_async(goal)
        if not wait_until(future.done, 5.0, "导航目标发送超时"):
            raise SystemExit(3)
        goal_handle = future.result()

        if goal_handle is None or not goal_handle.accepted:
            print("导航目标未被接受。")
            raise SystemExit(3)

        print("导航目标已接受，等待到达……")

        result_future = goal_handle.get_result_async()
        started = time.monotonic()
        lost_since = None
        while not result_future.done():
            rclpy.spin_once(node, timeout_sec=0.12)
            now = time.monotonic()
            if now - started > args.nav_timeout:
                break
            if not control_chain_ready() or pose_now() is None:
                lost_since = lost_since or now
                if now - lost_since >= 1.5:
                    print("安全链路或传感器数据中断，正在取消导航。", flush=True)
                    goal_handle.cancel_goal_async()
                    raise SystemExit(6)
            else:
                lost_since = None
        if not result_future.done():
            print("导航超时，正在请求取消目标。", flush=True)
            try:
                cancel_future = goal_handle.cancel_goal_async()
                rclpy.spin_until_future_complete(node, cancel_future, timeout_sec=5.0)
                if cancel_future.done() and cancel_future.result() and cancel_future.result().goals_canceling:
                    print("Nav2 已接受取消请求。", flush=True)
                    rclpy.spin_until_future_complete(node, result_future, timeout_sec=5.0)
                    if result_future.done():
                        print("Nav2 已返回终止结果，请确认底盘停止。", flush=True)
                    else:
                        print("警告：未确认导航停止，请现场检查小车！", flush=True)
                else:
                    print("警告：取消未确认，请现场检查并停止小车！", flush=True)
            except Exception as exc:
                print("警告：取消请求异常：%s；请现场检查小车！"%exc, flush=True)
            raise SystemExit(124)

        result = result_future.result()

        if result and result.status == GoalStatus.STATUS_SUCCEEDED:
            current = pose_now()
            error = (
                math.hypot(current[0] - args.x, current[1] - args.y)
                if current is not None
                else float("inf")
            )
            if error > 0.35:
                print(
                    f"Nav2 报成功但终点偏差 {error:.2f} m，请现场检查。",
                    flush=True,
                )
                raise SystemExit(4)
            print("导航成功：已到达目标位置。")
        else:
            print("导航未成功完成，请检查 Nav2 状态。")
            raise SystemExit(4)

    except KeyboardInterrupt:
        print("收到停止请求。")
        if goal_handle is not None:
            try:
                cancel = goal_handle.cancel_goal_async()
                rclpy.spin_until_future_complete(
                    node, cancel, timeout_sec=3.0
                )
                print("已尝试取消导航目标，请确认小车停止。")
            except KeyboardInterrupt:
                print("取消请求被中断，请检查小车状态。")
        raise SystemExit(130)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
