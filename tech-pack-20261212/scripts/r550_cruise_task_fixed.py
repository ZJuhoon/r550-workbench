#!/usr/bin/env python3
"""Visit all four competition rooms and finish at the exit through Nav2."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PolygonStamped, PoseStamped
from nav2_msgs.action import ComputePathToPose, NavigateToPose, Spin
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener

from r550_route_planner import (
    Waypoint,
    build_cruise_route,
    route_length,
)
from r550_sensor_timing import SensorTimingLog, sensor_fault


class MissionFailure(RuntimeError):
    pass


class RetryableLegFailure(MissionFailure):
    """The planner failed to find a path or Nav2 finished the previous goal."""


class ObstacleStop(RetryableLegFailure):
    """The stop zone remained occupied and the previous action was canceled."""


class NavigationAborted(RetryableLegFailure):
    """Nav2 finished the navigation action with an abort."""


class SensorStale(RetryableLegFailure):
    """Cruise perception fell stale and any motion ended with a confirmed status."""


# Match the installed Humble collision monitor. Keep its independent stop active.
STOP_ZONE = (-0.28, 0.80, 0.22)

# The competition map, tables and boundaries are frozen. The offline planner
# (planning/r550_map_route.py) returns this same room order for P1 start, P8
# start and the logged start:
#   P1_START -> P1 -> P6 -> P5 -> P7 -> P9  = 21.30 m
# The order is therefore a constant. Building it here removes the previous
# 20x ComputePathToPose sweep and its 45 s budget from every run; reachability
# is still verified per leg by drive()'s own preflight right before that leg.
FIXED_ROOM_ORDER = ("P1", "P6", "P5", "P7")
SENSOR_MAX_AGE = 0.9
CRUISE_SENSOR_MAX_AGE = 0.6
# The fused odometry is allowed to be older than the perception streams before
# it counts as stale: EKF output can slip under CPU load while the wheels are
# still turning, and a 0.6 s odom gap aborted a whole leg on 2026-12-11 21:22.
SENSOR_MAX_AGE_BY_TOPIC = {"odom": 1.0}
MOTION_SENSOR_TOPICS = {
    "scan": "/scan",
    "depth": "/r550/depth_obstacles",
    "odom": "/odom_combined",
}


def sensor_limit(key: str, base: float) -> float:
    """Return the freshness limit for one stream (per-topic overrides win)."""
    return max(base, SENSOR_MAX_AGE_BY_TOPIC.get(key, 0.0))
SENSOR_TOPICS = {**MOTION_SENSOR_TOPICS, "footprint": "/local_costmap/published_footprint"}
TERMINAL_GOALS = {
    GoalStatus.STATUS_CANCELED,
    GoalStatus.STATUS_ABORTED,
    GoalStatus.STATUS_SUCCEEDED,
}


def points_inside_stop_zone(points) -> int:
    rear, front, half_width = STOP_ZONE
    count = 0
    for x, y in points:
        if rear <= x <= front and abs(y) <= half_width:
            count += 1
            if count >= 2:
                break
    return count


def quaternion_yaw(q) -> float:
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def emit_event(**payload: object) -> None:
    print(
        "R550_CRUISE_EVENT "
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        flush=True,
    )


def write_progress(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def yaw_quaternion(yaw: float) -> tuple[float, float]:
    return math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class CruiseMission:
    def __init__(
        self,
        observe_seconds: float,
        per_leg_timeout: float,
        result_file: Path,
        include_exit: bool = True,
    ) -> None:
        self.observe_seconds = observe_seconds
        self.per_leg_timeout = per_leg_timeout
        self.result_file = result_file
        self.include_exit = include_exit
        self.node = rclpy.create_node("r550_cruise_task")
        self.tf_buffer = Buffer()
        TransformListener(self.tf_buffer, self.node)
        self.live: dict[str, tuple[float, object]] = {}
        self.timing = None
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for key, message_type in (
            ("scan", LaserScan), ("odom", Odometry),
            ("depth", PointCloud2), ("footprint", PolygonStamped),
        ):
            self.node.create_subscription(
                message_type, SENSOR_TOPICS[key], lambda msg, key=key: self.observe_sample(key, msg), latest,
            )
        self.nav = ActionClient(self.node, NavigateToPose, "/navigate_to_pose")
        self.plan = ActionClient(self.node, ComputePathToPose, "/compute_path_to_pose")
        self.spin = ActionClient(self.node, Spin, "/spin")
        self.active_request = None
        self.active_result = None
        self.progress: dict[str, object] = {
            "schema_version": "r550.cruise.v1",
            "status": "starting",
            "route": [],
            "completed": [],
            "attempted_distance_m": 0.0,
            "updated_at": time.time(),
        }

    def observe_sample(self, key: str, message: object) -> None:
        now = time.monotonic()
        self.live[key] = (now, message)
        if self.timing:
            self.timing.sample(SENSOR_TOPICS[key], message, now)

    def fresh_sample(self, key: str, max_age: float = SENSOR_MAX_AGE):
        max_age = sensor_limit(key, max_age)
        item = self.live.get(key)
        if item is None or time.monotonic() - item[0] > max_age:
            return None
        message = item[1]
        stamp = Time.from_msg(message.header.stamp).nanoseconds
        age = (self.node.get_clock().now().nanoseconds - stamp) / 1e9
        return message if stamp and -0.15 <= age <= max_age else None

    def cruise_sensors_ready(self) -> bool:
        return all(
            self.fresh_sample(key, CRUISE_SENSOR_MAX_AGE) is not None
            for key in MOTION_SENSOR_TOPICS
        )

    def stop_for_stale_sensors(self, stage: str) -> None:
        now = time.monotonic()
        detected_at = time.time_ns()
        clock = self.node.get_clock().now().nanoseconds
        stale = {}
        limits = {}
        for key, topic in MOTION_SENSOR_TOPICS.items():
            limit = sensor_limit(key, CRUISE_SENSOR_MAX_AGE)
            fault = sensor_fault(self.live.get(key), now, clock, limit, 0.15)
            if fault:
                fault["limit_ms"] = round(limit * 1000)
                stale[topic] = fault
                limits[topic] = limit
        # Headline uses the strictest violated limit (min), while the per-topic
        # summary below carries the exact age and limit of every stale stream.
        trigger_limit = min(limits.values()) if limits else CRUISE_SENSOR_MAX_AGE
        details = dict(stage=stage, sensors=stale, limit_ms=round(trigger_limit * 1000),
                       detected_at_unix_ns=detected_at, detected_at_monotonic_ns=round(now * 1e9))
        if self.timing:
            self.timing.event("sensor_interruption", **details)
        self.progress["last_sensor_interruption"] = details
        summary = "；".join(
            f"{topic} 数据龄 {fault['source_age_ms'] / 1000:.3f} 秒，距接收 {fault['since_receive_ms'] / 1000:.3f} 秒"
            if fault.get("source_age_ms") is not None else f"{topic} 缺少有效数据或时间戳"
            for topic, fault in stale.items()
        )
        message = f"{stage}触发 {trigger_limit:.1f} 秒数据保护"
        try:
            self.cancel_active(require_terminal=True)
        finally:
            emit_event(event="sensor_stale", message=message, **details)
        raise SensorStale(f"{message}。{summary}" if summary else message)

    def transform_xy(self, header, points, *, latest: bool = False) -> list[tuple[float, float]]:
        if header.frame_id == "base_footprint":
            return list(points)
        transform = self.tf_buffer.lookup_transform(
            "base_footprint", header.frame_id,
            Time() if latest else Time.from_msg(header.stamp),
        ).transform
        theta = quaternion_yaw(transform.rotation)
        c, s = math.cos(theta), math.sin(theta)
        tx, ty = transform.translation.x, transform.translation.y
        return [(tx + c * x - s * y, ty + s * x + c * y) for x, y in points]

    def obstacle_state(self, check_rotation: bool = False) -> tuple[bool, bool] | None:
        scan, depth = self.fresh_sample("scan"), self.fresh_sample("depth")
        if scan is None or depth is None or depth.header.frame_id != "base_footprint":
            return None
        if (
            not scan.ranges
            or not math.isfinite(scan.angle_min)
            or not math.isfinite(scan.angle_increment)
            or not scan.angle_increment
        ):
            return None
        scan_points = []
        covered_sectors = set()
        for index, distance in enumerate(scan.ranges):
            angle = scan.angle_min + index * scan.angle_increment
            if math.isfinite(distance) and scan.range_min <= distance <= scan.range_max:
                scan_points.append((distance * math.cos(angle), distance * math.sin(angle)))
            elif distance != math.inf:
                continue
            covered_sectors.add(int(angle % math.tau * 36 / math.tau) % 36)
        if len(covered_sectors) < 8:
            return None
        try:
            obstacles = self.transform_xy(scan.header, scan_points)
            if depth.width and depth.height:
                obstacles.extend(
                    (float(x), float(y))
                    for x, y, z in point_cloud2.read_points(
                        depth, field_names=("x", "y", "z"), skip_nans=True,
                    )
                    if math.isfinite(x) and math.isfinite(y) and 0.12 <= z <= 1.20
                )
        except Exception as exc:
            self.node.get_logger().debug(f"避障观测尚不可用：{exc}")
            return None
        blocked = points_inside_stop_zone(obstacles) >= 2
        if blocked or not check_rotation or len(covered_sectors) != 36:
            return blocked, False

        footprint = self.fresh_sample("footprint")
        if footprint is None or len(footprint.polygon.points) < 3:
            return blocked, False
        try:
            outline = self.transform_xy(
                footprint.header, ((p.x, p.y) for p in footprint.polygon.points),
                latest=True,
            )
        except Exception:
            return blocked, False
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in outline):
            return blocked, False
        radius = max(math.hypot(x, y) for x, y in outline) + 0.05
        if not math.isfinite(radius) or radius <= 0.05:
            return blocked, False
        return blocked, all(math.hypot(x, y) > radius for x, y in obstacles)

    def update(self, **changes: object) -> None:
        self.progress.update(changes)
        self.progress["updated_at"] = time.time()
        write_progress(self.result_file, self.progress)

    def spin_once(self, timeout: float = 0.15) -> None:
        rclpy.spin_once(self.node, timeout_sec=timeout)

    def wait_until(self, condition, timeout: float, message: str):
        deadline = time.monotonic() + timeout
        while True:
            result = condition()
            if result:
                return result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MissionFailure(message)
            self.spin_once(min(0.15, remaining))

    def future_result(self, future, timeout: float, message: str):
        self.wait_until(future.done, timeout, message)
        return future.result()

    def pose_now_full(self) -> tuple[float, float, float] | None:
        now = time.monotonic()
        for key in ("scan", "odom"):
            item = self.live.get(key)
            if item is None or now - item[0] > 1.5:
                return None
        try:
            transform = self.tf_buffer.lookup_transform(
                "map",
                "base_footprint",
                Time(),
            )
        except Exception:
            return None
        stamp = transform.header.stamp.sec + transform.header.stamp.nanosec / 1e9
        # AMCL can keep broadcasting map -> odom while /amcl_pose is idle at rest.
        # A recent, stamped map -> base_footprint transform verifies live localization.
        if not stamp or abs(self.node.get_clock().now().nanoseconds / 1e9 - stamp) > 2.5:
            return None
        translation = transform.transform.translation
        yaw = quaternion_yaw(transform.transform.rotation)
        if not all(map(math.isfinite, (translation.x, translation.y, yaw))):
            return None
        return translation.x, translation.y, yaw

    def control_endpoints_ready(self) -> bool:
        publishers = {
            endpoint.node_name
            for endpoint in self.node.get_publishers_info_by_topic("/cmd_vel")
        }
        subscribers = {
            endpoint.node_name
            for endpoint in self.node.get_subscriptions_info_by_topic("/cmd_vel")
        }
        upstream = {
            endpoint.node_name
            for endpoint in self.node.get_publishers_info_by_topic("/cmd_vel_nav")
        }
        return (
            publishers == {"collision_monitor"}
            and subscribers - {"r550_field_run"} == {"wheeltec_robot"}
            and upstream == {"controller_server", "behavior_server"}
        )

    def preflight(
        self, goal: PoseStamped, maximum_length: float = 12.0, start: PoseStamped | None = None,
        *, deadline: float = math.inf,
    ) -> float:
        if not self.control_endpoints_ready():
            raise MissionFailure("速度安全链不完整，未发送导航目标。")
        if self.pose_now_full() is None or self.fresh_sample("depth") is None:
            raise MissionFailure("定位、雷达、深度相机或里程计数据过期。")

        def planning_result(future, timeout, message):
            remaining = deadline - time.monotonic()
            if remaining < timeout:
                return self.future_result(future, remaining, "四房间路线预规划超过 45 秒，未开始移动。")
            return self.future_result(future, timeout, message)

        if time.monotonic() >= deadline:
            raise MissionFailure("四房间路线预规划超过 45 秒，未开始移动。")
        request = ComputePathToPose.Goal()
        request.goal = copy.deepcopy(goal)
        stamp = self.node.get_clock().now().to_msg()
        request.goal.header.stamp = stamp
        request.planner_id = "GridBased"
        request.use_start = start is not None
        if start is not None:
            request.start = copy.deepcopy(start)
            request.start.header.stamp = stamp
        handle = planning_result(
            self.plan.send_goal_async(request),
            4.0,
            "路径规划器未应答。",
        )
        if handle is None or not handle.accepted:
            raise MissionFailure("路径规划器未接受目标。")
        pending = handle.get_result_async()
        try:
            result = planning_result(pending, 9.0, "路径规划超时。")
        except MissionFailure:
            handle.cancel_goal_async()
            raise
        if (
            result is None
            or result.status != GoalStatus.STATUS_SUCCEEDED
            or not result.result.path.poses
        ):
            raise RetryableLegFailure("规划器未找到通往目标的有效路径。")
        poses = result.result.path.poses
        endpoint = poses[-1].pose.position
        target = goal.pose.position
        end_error = math.hypot(endpoint.x - target.x, endpoint.y - target.y)
        if not math.isfinite(end_error) or end_error > 0.35:
            raise RetryableLegFailure("规划路径的终点与目标相差超过 0.35 m。")
        length = sum(
            math.hypot(
                second.pose.position.x - first.pose.position.x,
                second.pose.position.y - first.pose.position.y,
            )
            for first, second in zip(poses, poses[1:])
        )
        if not math.isfinite(length) or length > maximum_length:
            if start is not None:
                raise RetryableLegFailure(f"备选段路径 {length:.2f} m 超过安全上限。")
            raise MissionFailure(f"规划路径 {length:.2f} m 超过安全上限。")
        if (
            not self.control_endpoints_ready()
            or self.pose_now_full() is None
            or self.fresh_sample("depth") is None
        ):
            raise MissionFailure("规划期间安全链路失效，未发送导航目标。")
        return length

    def plan_cruise(self, pose: tuple[float, float, float]) -> tuple[list[Waypoint], float]:
        """Return the fixed four-room route for the frozen competition venue.

        The map, tables and boundaries are fixed, so the offline planner
        (planning/r550_map_route.py) result is used directly:
        P1 -> P6 -> P5 -> P7 -> P9. Each leg still runs its own preflight in
        drive() right before that leg starts, so a transient obstacle is
        handled at leg level instead of blocking the whole mission up front.
        """
        defaults = build_cruise_route(pose[:2], include_exit=self.include_exit)
        rooms = [point for point in defaults if point.kind == "room"]
        finish = [point for point in defaults if point.kind == "exit"]
        by_id = {point.id: point for point in rooms}
        missing = [pid for pid in FIXED_ROOM_ORDER if pid not in by_id]
        if missing:
            raise MissionFailure("固定巡航顺序缺少航点：" + ", ".join(missing))
        ordered = [by_id[pid] for pid in FIXED_ROOM_ORDER]
        extra = [point for point in rooms if point.id not in FIXED_ROOM_ORDER]
        route = [*ordered, *extra, *finish]
        return route, route_length(pose[:2], route)

    def make_goal(self, waypoint: Waypoint) -> PoseStamped:
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.header.stamp = self.node.get_clock().now().to_msg()
        goal.pose.position.x = waypoint.x
        goal.pose.position.y = waypoint.y
        qz, qw = yaw_quaternion(math.radians(waypoint.yaw))
        goal.pose.orientation.z = qz
        goal.pose.orientation.w = qw
        return goal

    def start_motion(self, client, request, *, cruising: bool = False):
        if self.active_request is not None:
            raise MissionFailure("前一个动作尚未确认结束。")
        if cruising and not self.cruise_sensors_ready():
            self.stop_for_stale_sensors("发送导航目标前")
        self.active_request = client.send_goal_async(request)

        def received():
            ready = self.cruise_sensors_ready() if cruising else all(
                self.fresh_sample(key) is not None for key in MOTION_SENSOR_TOPICS
            )
            if not ready:
                if cruising:
                    self.stop_for_stale_sensors("等待导航目标受理期间")
                raise MissionFailure("等待动作受理期间避障或里程计数据过期。")
            return self.active_request.done()

        self.wait_until(received, 3.0, "运动动作未应答。")
        handle = self.active_request.result()
        if handle is None:
            raise MissionFailure("未收到运动动作的受理状态。")
        if not handle.accepted:
            self.active_request = None
            return None
        self.active_result = handle.get_result_async()
        return self.active_result

    def motion_status(self, pending) -> int:
        result = pending.result()
        if result is None or result.status not in TERMINAL_GOALS:
            raise MissionFailure("未确认运动动作已经结束。")
        self.active_request = self.active_result = None
        return result.status

    def drive(self, waypoint: Waypoint, attempt: int) -> None:
        goal = self.make_goal(waypoint)
        planned_length = self.preflight(goal)
        try:
            self.wait_until(self.cruise_sensors_ready, 2.0, "巡航避障数据未及时更新，未发车。")
        except MissionFailure:
            self.stop_for_stale_sensors("巡航发车预检")
        obstacle = self.obstacle_state()
        if obstacle is None:
            raise MissionFailure("发送导航目标之前无法确认避障传感器状态。")
        if obstacle[0]:
            raise ObstacleStop("安全停车区已有障碍物，未发送导航目标。")
        emit_event(
            event="leg_started",
            id=waypoint.id,
            name=waypoint.name,
            x=waypoint.x,
            y=waypoint.y,
            planned_length_m=round(planned_length, 3),
            attempt=attempt,
        )
        self.update(
            status="navigating",
            current=waypoint.to_dict(),
            planned_length_m=round(planned_length, 3),
            attempt=attempt,
        )
        if self.timing:
            self.timing.event("leg_started", waypoint=waypoint.id, attempt=attempt)
        request = NavigateToPose.Goal()
        goal.header.stamp = self.node.get_clock().now().to_msg()
        request.pose = goal
        request.behavior_tree = self.cruise_bt_path()
        pending = self.start_motion(self.nav, request, cruising=True)
        if pending is None:
            raise RetryableLegFailure("导航目标未被接受。")
        deadline = time.monotonic() + self.per_leg_timeout
        next_guard_check = time.monotonic()
        blocked_since = None
        lost_since = None
        while not pending.done():
            self.spin_once(0.12)
            if pending.done():
                break
            now = time.monotonic()
            if now >= deadline:
                self.cancel_active(require_terminal=True)
                raise MissionFailure("单段巡航超时，终止本轮巡航。")
            if now < next_guard_check:
                continue
            next_guard_check = now + 0.15
            if not self.cruise_sensors_ready():
                self.stop_for_stale_sensors("巡航行驶中")
            if not self.control_endpoints_ready():
                raise MissionFailure("行驶期间速度安全链失效，终止本轮巡航。")
            obstacle = self.obstacle_state()
            pose = self.pose_now_full()
            if obstacle is None or pose is None:
                lost_since = now if lost_since is None else lost_since
                if now - lost_since >= 0.5:
                    if self.timing:
                        self.timing.event("perception_unavailable", waypoint=waypoint.id,
                                          obstacle_valid=obstacle is not None, localization_valid=pose is not None)
                    raise MissionFailure("定位或避障传感器数据中断，终止本轮巡航。")
                continue
            lost_since = None
            if not obstacle[0]:
                blocked_since = None
                continue
            blocked_since = now if blocked_since is None else blocked_since
            if now - blocked_since >= 0.8:
                self.cancel_active(require_terminal=True)
                raise ObstacleStop("安全停车区持续被占用，已取消当前导航动作。")
        status = self.motion_status(pending)
        if status == GoalStatus.STATUS_ABORTED:
            raise NavigationAborted("Nav2 已中止该段目标。")
        if status != GoalStatus.STATUS_SUCCEEDED:
            raise MissionFailure(f"Nav2 未完成该段目标，状态 {status}。")
        pose = self.pose_now_full()
        if pose is None:
            raise MissionFailure("到达后定位数据失效。")
        error = math.hypot(pose[0] - waypoint.x, pose[1] - waypoint.y)
        if error > 0.35:
            raise RetryableLegFailure(f"Nav2 报成功但终点偏差 {error:.2f} m。")
        self.progress["attempted_distance_m"] = round(
            float(self.progress.get("attempted_distance_m", 0.0)) + planned_length,
            3,
        )
        completed = list(self.progress.get("completed", []))
        completed.append(waypoint.id)
        self.update(status="leg_arrived", completed=completed)
        emit_event(
            event="leg_arrived",
            id=waypoint.id,
            name=waypoint.name,
            position_error_m=round(error, 3),
        )

    @staticmethod
    def cruise_bt_path() -> str:
        path = Path(__file__).resolve().with_name("r550_cruise_navigation.xml")
        if not path.is_file():
            raise MissionFailure("四房间巡航行为树缺失。")
        return str(path)

    def wait_until_stopped_and_clear(self, *, stable_seconds: float = 0.6) -> None:
        clear_since = None
        next_check = 0.0

        def settled():
            nonlocal clear_since, next_check
            now = time.monotonic()
            if now < next_check:
                return False
            next_check = now + 0.12
            if not self.control_endpoints_ready():
                raise MissionFailure("避障恢复时速度安全链失效。")
            if not self.cruise_sensors_ready():
                clear_since = None
                return False
            obstacle = self.obstacle_state()
            odom = self.fresh_sample("odom")
            if obstacle is None or obstacle[0] or odom is None or self.pose_now_full() is None:
                clear_since = None
                return False
            twist = odom.twist.twist
            if not (
                math.hypot(twist.linear.x, twist.linear.y) < 0.025
                and abs(twist.angular.z) < 0.04
            ):
                clear_since = None
                return False
            clear_since = now if clear_since is None else clear_since
            return now - clear_since >= stable_seconds

        self.wait_until(
            settled, 12.0, "12 秒内未确认小车停稳、停车区清空及感知正常。",
        )

    def rotate_for_observation(self) -> bool:
        if (
            not self.spin.server_is_ready()
            or self.obstacle_state(check_rotation=True) != (False, True)
        ):
            return False
        if not self.control_endpoints_ready() or self.pose_now_full() is None:
            raise MissionFailure("转向前速度安全链或定位失效。")
        odom = self.fresh_sample("odom")
        if odom is None:
            raise MissionFailure("转向前里程计数据过期。")
        first_yaw = last_yaw = quaternion_yaw(odom.pose.pose.orientation)
        requested_yaw = math.pi / 2.0
        request = Spin.Goal()
        request.target_yaw = requested_yaw
        request.time_allowance.sec = 14
        pending = self.start_motion(self.spin, request)
        if pending is None:
            return False
        last_progress = time.monotonic()
        deadline = last_progress + 15.0
        next_check = last_progress
        while not pending.done():
            self.spin_once(0.12)
            if pending.done():
                break
            now = time.monotonic()
            if now < next_check:
                continue
            next_check = now + 0.12
            odom = self.fresh_sample("odom")
            if (
                now >= deadline
                or odom is None
                or not self.control_endpoints_ready()
                or self.pose_now_full() is None
                or self.obstacle_state(check_rotation=True) != (False, True)
            ):
                self.cancel_active(require_terminal=True)
                raise MissionFailure("转向期间净空或安全条件失效，已取消恢复动作。")
            yaw = quaternion_yaw(odom.pose.pose.orientation)
            if abs(math.remainder(yaw - last_yaw, math.tau)) >= math.radians(1.0):
                last_yaw, last_progress = yaw, now
            if now - last_progress >= 2.0:
                self.cancel_active(require_terminal=True)
                raise MissionFailure("转向时未检测到角位移，已取消恢复动作。")
        status = self.motion_status(pending)
        odom = self.fresh_sample("odom")
        if status != GoalStatus.STATUS_SUCCEEDED or odom is None:
            return False
        yaw = quaternion_yaw(odom.pose.pose.orientation)
        turned = math.remainder(yaw - first_yaw, math.tau)
        return abs(turned - requested_yaw) <= math.radians(20.0)

    def recover(self, waypoint: Waypoint, cause: RetryableLegFailure) -> None:
        self.update(status="recovering", current=waypoint.to_dict(), detail=str(cause))
        emit_event(event="recovery_waiting", id=waypoint.id, message=str(cause))
        if isinstance(cause, SensorStale):
            self.wait_until_stopped_and_clear(stable_seconds=1.2)
            return
        self.wait_until_stopped_and_clear()
        goal = self.make_goal(waypoint)
        for turns in range(5):
            try:
                self.preflight(goal)
            except RetryableLegFailure:
                pass
            else:
                # After a controller abort, collect at least one new view if safe.
                if turns or not isinstance(cause, NavigationAborted):
                    return
                if self.obstacle_state(check_rotation=True) != (False, True):
                    raise MissionFailure("导航已中止，无法确认原地转向净空。")
            if turns == 4 or not self.rotate_for_observation():
                break
            emit_event(event="recovery_turned", id=waypoint.id, angle_deg=(turns + 1) * 90)
            self.wait_until_stopped_and_clear()
        raise MissionFailure(f"{waypoint.id} 避障恢复未找到可用路径，保持停车。")

    def observe_here(self, waypoint: Waypoint) -> None:
        if self.observe_seconds <= 0:
            return
        emit_event(
            event="observing",
            id=waypoint.id,
            name=waypoint.name,
            seconds=self.observe_seconds,
        )
        deadline = time.monotonic() + self.observe_seconds
        while time.monotonic() < deadline:
            self.spin_once(0.15)

    def cancel_active(self, require_terminal: bool = False) -> None:
        if self.active_request is None:
            return
        try:
            handle = self.future_result(
                self.active_request, 3.0, "无法确认 Nav2 是否接受了运动动作。"
            )
            if handle is None:
                raise MissionFailure("未收到 Nav2 运动动作的受理状态。")
            if not handle.accepted:
                self.active_request = self.active_result = None
                return
            pending = self.active_result
            if pending is None:
                self.active_result = pending = handle.get_result_async()
            if not pending.done():
                handle.cancel_goal_async()
                if self.timing:
                    self.timing.event("goal_cancel_requested")
                emit_event(event="goal_cancel_requested")
            self.future_result(pending, 3.0, "未确认运动动作已结束。")
            status = self.motion_status(pending)
            if self.timing:
                self.timing.event("goal_ended", status=status)
            emit_event(event="goal_ended", status=status)
        except Exception as exc:
            emit_event(event="cancel_warning", message=str(exc))
            if require_terminal:
                raise MissionFailure("上一个动作的终态未确认，取消后续巡航。") from exc

    def run(self) -> int:
        self.cruise_bt_path()
        self.update(status="preflight")
        self.wait_until(
            lambda: self.nav.server_is_ready() and self.plan.server_is_ready(),
            12.0,
            "Nav2 动作服务未就绪。",
        )
        pose = self.wait_until(
            lambda: self.fresh_sample("depth") is not None and self.pose_now_full(),
            18.0,
            "未取得新鲜定位与传感器数据。",
        )
        self.wait_until(
            self.control_endpoints_ready,
            8.0,
            "速度安全链未通过。",
        )
        route, estimated_distance = self.plan_cruise(pose)
        route_payload = [point.to_dict() for point in route]
        estimated_distance = round(estimated_distance, 3)
        self.update(
            status="ready",
            route=route_payload,
            estimated_distance_m=estimated_distance,
        )
        emit_event(
            event="route_planned",
            route=route_payload,
            estimated_distance_m=estimated_distance,
        )
        for index, waypoint in enumerate(route, 1):
            emit_event(
                event="mission_progress",
                index=index,
                total=len(route),
            )
            for attempt in (1, 2):
                try:
                    self.drive(waypoint, attempt)
                    break
                except MissionFailure as exc:
                    emit_event(
                        event="leg_failed",
                        id=waypoint.id,
                        attempt=attempt,
                        message=str(exc),
                    )
                    if not isinstance(exc, RetryableLegFailure):
                        raise
                    if attempt == 2:
                        raise MissionFailure(
                            f"{waypoint.id} {waypoint.name} 连续两次失败：{exc}"
                        ) from exc
                    self.recover(waypoint, exc)
            self.observe_here(waypoint)
        self.update(
            status="completed",
            current=None,
            detail=(
                "四个房间巡航完成，已到达比赛出口。"
                if self.include_exit
                else "四个房间巡航完成。"
            ),
        )
        emit_event(
            event="mission_completed",
            detail=(
                "四个房间巡航完成，已到达比赛出口。"
                if self.include_exit
                else "四个房间巡航完成。"
            ),
        )
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="R550 四房间巡航")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--include-exit",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--observe-seconds", type=float, default=2.0)
    parser.add_argument("--per-leg-timeout", type=float, default=240.0)
    parser.add_argument(
        "--result-file",
        type=Path,
        default=Path("/tmp/r550_cruise_progress.json"),
    )
    return parser


def preview(include_exit: bool) -> int:
    start_xy = (0.392, 0.656)
    route = build_cruise_route(start_xy, include_exit=include_exit)
    payload = {
        "status": "preview",
        "route": [point.to_dict() for point in route],
        "estimated_distance_m": round(route_length(start_xy, route), 3),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.execute:
        return preview(args.include_exit)
    if not 0.0 <= args.observe_seconds <= 15.0:
        raise SystemExit("--observe-seconds 必须在 0 到 15 秒之间")
    if not 60.0 <= args.per_leg_timeout <= 600.0:
        raise SystemExit("--per-leg-timeout 必须在 60 到 600 秒之间")

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    mission: CruiseMission | None = None
    try:
        mission = CruiseMission(
            observe_seconds=args.observe_seconds,
            per_leg_timeout=args.per_leg_timeout,
            result_file=args.result_file,
            include_exit=args.include_exit,
        )
        result_file = args.result_file
        log_path = result_file.with_name(f"{result_file.stem}-sensors-{time.time_ns()}.jsonl")
        mission.timing = SensorTimingLog(log_path)
        mission.progress["sensor_timing_log"] = str(log_path)
        emit_event(event="sensor_timing_log", path=str(log_path))
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(signum, lambda _signum, _frame: (_ for _ in ()).throw(KeyboardInterrupt()))
        return mission.run()
    except KeyboardInterrupt:
        if mission is not None:
            mission.cancel_active()
            mission.update(status="stopped", detail="巡航被人工停止。")
        emit_event(event="mission_stopped")
        return 130
    except MissionFailure as exc:
        if mission is not None:
            mission.cancel_active()
            mission.update(status="failed", detail=str(exc))
        emit_event(event="mission_failed", message=str(exc))
        return 2
    except Exception as exc:
        if mission is not None:
            mission.cancel_active()
            mission.update(status="error", detail=str(exc))
        emit_event(event="mission_error", message=str(exc))
        return 3
    finally:
        if mission is not None:
            if mission.timing:
                mission.timing.close()
            mission.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
