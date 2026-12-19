#!/usr/bin/env python3
"""One search leg or guarded observation. Runs only as a separate SSH process."""
import argparse
import fcntl
import heapq
from itertools import islice
import json
import math
import os
import select
import signal
import sys
import time

import r550_cruise_task as nav
from r550_route_planner import DEFAULT_ROOMS, Waypoint

SEARCH_DRIFT_LIMIT_M = 1.0

# P3/P4 are surveyed map points. J is a clearance-checked point in the study
# approach on r550_room_20261117_205100_table_closed_solid.pgm.
ANCHORS = {v["id"]: (name, v["x"], v["y"]) for name, v in DEFAULT_ROOMS.items()}
ANCHORS.update(P3=("走廊中央", -1.040210366, 6.547018528),
               P4=("卧室门口", .796001494, 7.158985615),
               J=("书房通道", -1.85, 5.05))
EDGES = (("P1", "P3"), ("P3", "P4"), ("P4", "P5"), ("P3", "P7"),
         ("P1", "J"), ("J", "P6"), ("J", "P3"))


def search_route(pose, destination):
    """Choose milestones, never a line to drive. Nav2 plans each actual leg."""
    xy = {k: v[1:] for k, v in ANCHORS.items()}
    start = pose[:2]
    if not all(map(math.isfinite, start)):
        raise nav.MissionFailure("寻物起点坐标无效。")
    # Join the nearest corridor from either end. Projecting on the edge avoids
    # going back to the last room when resuming midway along a corridor.
    def offset(pair):
        a, b = (xy[k] for k in pair)
        dx, dy = b[0]-a[0], b[1]-a[1]
        t = ((start[0]-a[0])*dx + (start[1]-a[1])*dy)/(dx*dx+dy*dy)
        t = min(1., max(0., t))
        return math.dist(start, (a[0]+t*dx, a[1]+t*dy))
    edge = min(EDGES, key=offset)
    roots = [min(xy, key=lambda k: math.dist(start, xy[k]))]
    if math.dist(start, xy[roots[0]]) > .35 and offset(edge) <= .85:
        roots = edge
    queue = [(math.dist(start, xy[k]), (k,)) for k in roots]
    heapq.heapify(queue)
    visited = set()
    while queue:
        cost, path = heapq.heappop(queue)
        key = path[-1]
        if key == destination.id:
            break
        if key in visited:
            continue
        visited.add(key)
        for a, b in EDGES:
            if key not in (a, b):
                continue
            other = b if a == key else a
            if other not in visited:
                heapq.heappush(queue, (cost+math.dist(xy[key], xy[other]), path+(other,)))
    else:
        raise nav.MissionFailure("未找到目标房间对应的中间点序列。")
    result = []
    for key, following in zip(path, path[1:]):
        x, y = xy[key]
        if not result and math.dist(start, (x, y)) <= .35:
            continue
        nx, ny = xy[following]
        yaw = math.degrees(math.atan2(ny-y, nx-x))
        result.append(Waypoint(key, ANCHORS[key][0], x, y, yaw, "via"))
    return result + [destination]


class SearchLeg(nav.CruiseMission):
    cancelling = False
    surveying = False

    def spin_once(self, timeout=0.15):
        if not self.cancelling:
            if self.surveying:
                self.poll_survey()
            elif select.select([sys.stdin], [], [], 0)[0]:
                raise KeyboardInterrupt
        super().spin_once(timeout)

    def poll_survey(self):
        if select.select([sys.stdin], [], [], 0)[0]:
            data = os.read(sys.stdin.fileno(), 128)
            if not data:
                raise KeyboardInterrupt
            for byte in data:
                if byte == ord("P"):
                    self.pause_requested = True
                elif byte == ord("R") and self.awaiting_resume:
                    self.awaiting_resume = False
                elif byte != ord("H"):
                    raise nav.MissionFailure("环视控制消息异常，停止。")
            self.last_contact = time.monotonic()
        if time.monotonic() - self.last_contact > 2.:
            raise nav.MissionFailure("视觉工作台心跳超时，停止环视。")

    def survey_stop(self, marker):
        self.cancel_active(require_terminal=True)
        self.wait_until_stopped_and_clear()
        self.check_drift()
        self.pause_requested = False
        self.awaiting_resume = True
        print(marker, flush=True)
        deadline = time.monotonic() + 300.
        while self.awaiting_resume:
            self.spin_once(.05)
            if time.monotonic() >= deadline:
                raise nav.MissionFailure("等待语音完成超时。")
        self.wait_until_stopped_and_clear()
        self.check_drift()

    def survey_room(self):
        self.survey_stop("SURVEY_STOPPED")
        for lap in (1, 2):
            print(f"[寻物] 第 {lap}/2 圈开始", flush=True)
            self.scan_room(survey=True)
            self.wait_until_stopped_and_clear()
            self.check_drift()
            print(f"[寻物] 第 {lap}/2 圈完成", flush=True)
        self.survey_stop("SURVEY_FINAL")
        print("SURVEY_SUCCESS", flush=True)

    def cancel_active(self, require_terminal=False):
        self.cancelling = True
        try:
            super().cancel_active(require_terminal=require_terminal)
        finally:
            self.cancelling = False

    def ready(self):
        self.wait_until(lambda: self.nav.server_is_ready() and self.plan.server_is_ready(),
                        12., "Nav2 动作服务未就绪。")
        self.wait_until(lambda: self.pose_now_full() and self.cruise_sensors_ready(),
                        18., "定位或避障数据未就绪。")
        self.wait_until(self.control_endpoints_ready, 8., "速度安全链未通过。")
        self.wait_until_stopped_and_clear()

    def select_leg(self, point, attempt):
        # Also called on a fresh replan following a sensor pause.
        floor, world, local = self.room_maps(time.monotonic()+6.)
        pose = self.pose_now_full()
        if pose is None:
            raise nav.MissionFailure("分段规划前定位失效。")
        x, y = pose[:2]
        gx, gy = point.x, point.y
        print(f"[寻物分段] {self.segment} 起点({x:.2f},{y:.2f}) → ({gx:.2f},{gy:.2f}) "
              f"全局代价(起/终)={world.value(x,y)}/{world.value(gx,gy)} "
              f"局部代价(起/终)={local.value(x,y)}/{local.value(gx,gy)}", flush=True)
        if point.kind != "via":
            return super().select_leg(point, attempt)
        if floor.value(gx, gy) != 0:
            raise nav.MissionFailure(f"{point.id} 中间点不在静态地图自由区。")
        def clear(w, global_map, local_map):
            return (global_map.clear(w.x,w.y) and local_map.clear(w.x,w.y,local=True)
                    and nav.same_side(point,w.x,w.y,floor))
        if clear(point, world, local):
            return point, self.preflight(self.make_goal(point))
        deadline = time.monotonic()+12.
        tried = self.failed_alternates.get(point.id, [])
        for candidate in islice(nav.alternatives(point, floor, world, local, tried),
                                nav.MAX_ALTERNATES):
            if time.monotonic() >= deadline:
                break
            try:
                length = self.preflight(self.make_goal(candidate), deadline=deadline)
            except nav.RetryableLegFailure:
                continue
            _, new_world, new_local = self.room_maps(deadline)
            if clear(candidate, new_world, new_local):
                print(f"[寻物分段] {point.id} 改用邻近点 ({candidate.x:.2f},{candidate.y:.2f})",
                      flush=True)
                return candidate, length
        raise nav.NoRoomPath(f"{point.id} 中间点净空不足，未找到可达替代点。")

    def drive_segments(self, point, attempt):
        pose = self.pose_now_full()
        if pose is None:
            raise nav.MissionFailure("寻物起点定位无效。")
        route = search_route(pose, point)
        self.full_route = self.remaining = route
        print("[寻物路线] " + " → ".join(f"{p.id} {p.name}" for p in route), flush=True)
        self.update(status="planning", route=[w.to_dict() for w in route], attempt=attempt)
        for index, target in enumerate(route, 1):
            self.segment = f"{index}/{len(route)} {target.id} {target.name}"
            try:
                if index > 1:
                    self.wait_until_stopped_and_clear()
                self.update(status="planning", segment=self.segment, current=target.to_dict())
                self.drive_with_sensor_pauses(target, attempt)
            except nav.MissionFailure as exc:
                print(f"[寻物分段] {self.segment} 失败：{exc}", flush=True)
                raise
            print(f"[寻物分段] 已到达 {self.segment}", flush=True)

    def scan_room(self, survey=False):
        # Continuous scan, with the cruise rotation clearance check. Track actual
        # yaw so a sensor pause never starts a second complete revolution.
        self.wait_until(self.spin.server_is_ready, 10., "未收到旋转服务。")
        self.wait_until(lambda: self.fresh_sample("footprint"), 5., "缺少车体轮廓。")
        deadline = time.monotonic() + 35.
        remaining = math.tau
        previous = None
        progress_at = time.monotonic()
        def checked_yaw():
            if time.monotonic() >= deadline:
                raise nav.MissionFailure("环视超时。")
            if not self.cruise_sensors_ready():
                self.stop_for_stale_sensors("寻物环视")
            self.check_drift()
            if (not self.control_endpoints_ready()
                    or self.obstacle_state(check_rotation=True) != (False, True)):
                raise nav.MissionFailure("环视净空、定位或速度安全链未通过。")
            odom = self.fresh_sample("odom", nav.CRUISE_SENSOR_MAX_AGE)
            if odom is None:
                self.stop_for_stale_sensors("寻物环视")
            yaw = nav.quaternion_yaw(odom.pose.pose.orientation)
            if not math.isfinite(yaw):
                raise nav.MissionFailure("环视角度无效。")
            return yaw
        while remaining > math.radians(2.):
            try:
                if survey and self.pause_requested:
                    paused = time.monotonic()
                    self.survey_stop("SURVEY_STOPPED")
                    deadline += time.monotonic() - paused
                current = checked_yaw()
                if previous is not None:
                    remaining -= math.remainder(current - previous, math.tau)
                previous = current
                if remaining <= math.radians(2.):
                    return
                goal = nav.Spin.Goal()
                goal.target_yaw = min(remaining, math.tau)
                goal.time_allowance.sec = max(1, math.ceil(deadline - time.monotonic()))
                pending = self.start_motion(self.spin, goal, cruising=True)
                if pending is None:
                    raise nav.MissionFailure("Nav2 未接受环视动作。")
                progress_at, reference = time.monotonic(), remaining
                while not pending.done():
                    self.spin_once(.10)
                    current = checked_yaw()
                    remaining -= math.remainder(current - previous, math.tau)
                    previous = current
                    if survey and self.pause_requested and not pending.done():
                        break
                    if reference - remaining >= math.radians(.8):
                        progress_at, reference = time.monotonic(), remaining
                    if time.monotonic() - progress_at > 5.:
                        raise nav.MissionFailure("环视 5 秒无角位移。")
                if survey and not pending.done():
                    # A near-end pause must still cancel and confirm the old spin.
                    paused = time.monotonic()
                    self.survey_stop("SURVEY_STOPPED")
                    deadline += time.monotonic() - paused
                    continue
                if self.motion_status(pending) != nav.GoalStatus.STATUS_SUCCEEDED:
                    raise nav.MissionFailure("环视未正常结束。")
                if not survey:
                    return
                if reference - remaining < math.radians(.8) and remaining > math.radians(2.):
                    self.spin_once(.05)
                # Check measured yaw again before claiming a completed lap.
            except nav.SensorStale:
                self.wait_until_stopped_and_clear(stable_seconds=1.2)

    def check_arrival(self, point):
        state = json.loads(self.result_file.read_text(encoding="utf-8"))
        goal = state.get("current") or {}
        if state.get("status") != "leg_arrived" or goal.get("id") != point.id:
            raise nav.MissionFailure("当前位置与上次到达点不符，请重新指定房间。")
        self.arrival_xy = (goal["x"], goal["y"])
        self.check_drift()

    def check_drift(self):
        pose = self.pose_now_full()
        if pose is None:
            raise nav.MissionFailure("寻物定位失效，保持停车。")
        distance = math.dist(pose[:2], self.arrival_xy)
        if not math.isfinite(distance) or distance >= SEARCH_DRIFT_LIMIT_M:
            raise nav.MissionFailure(f"偏离到达点 {distance:.3f} m，达到 1.00 m 限制，停止原地寻物。")

    def execute(self, args, point):
        if getattr(args, "survey", False):
            self.surveying = True
            self.last_contact = time.monotonic()
            self.pause_requested = self.awaiting_resume = False
            self.ready()
            self.check_arrival(point)
            self.survey_room()
            return 0
        self.ready()
        if args.scan or args.here:
            self.check_arrival(point)
        if args.here:
            print("当前位置已确认，原地寻物，不下发平移目标。", flush=True)
            print("SEARCH_ARRIVED", flush=True)
            return 0
        if args.scan:
            self.scan_room()
            print("SPIN_SCAN_SUCCESS", flush=True)
            return 0
        try:
            self.drive_segments(point, args.attempt)
        except (nav.NoRoomPath, nav.RetryableLegFailure) as exc:
            if isinstance(exc, nav.SensorStale):
                raise
            self.cancel_active(require_terminal=True)
            self.wait_until_stopped_and_clear()
            print(f"SEARCH_RETRYABLE {exc}", flush=True)
            return 4
        print("SEARCH_ARRIVED", flush=True)
        return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--room", choices=list(DEFAULT_ROOMS), required=True)
    parser.add_argument("--attempt", type=int, choices=range(1, 6), default=1)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--scan", action="store_true")
    modes.add_argument("--survey", action="store_true")
    modes.add_argument("--here", action="store_true")
    args = parser.parse_args()
    data = DEFAULT_ROOMS[args.room]
    point = Waypoint(data["id"], args.room, data["x"], data["y"], data["yaw"])
    root = nav.CHECKPOINT.parent
    root.mkdir(parents=True, exist_ok=True)
    with nav.CHECKPOINT.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Private interpreter, shared motion lock, separate persistent state.
        nav.CHECKPOINT = root / "search_checkpoint.json"
        nav.rclpy.init(args=[], signal_handler_options=nav.SignalHandlerOptions.NO)
        mission = None
        def stop(*_):
            raise KeyboardInterrupt
        try:
            for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
                signal.signal(sig, stop)
            mission = SearchLeg(0., 180., root / "search_progress.json", include_exit=False)
            return mission.execute(args, point)
        except KeyboardInterrupt:
            if mission is not None:
                mission.cancel_active(require_terminal=True)
            print("SEARCH_CANCELED", flush=True)
            return 130
        except Exception as exc:
            print(f"寻物停止：{exc}", flush=True)
            return 2
        finally:
            for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
                signal.signal(sig, signal.SIG_IGN)
            if mission is not None:
                try:
                    mission.cancel_active(require_terminal=True)
                finally:
                    mission.node.destroy_node()
            if nav.rclpy.ok():
                nav.rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
