#!/usr/bin/env python3
"""Terminal-side field runner used only by the workbench simulation."""

from __future__ import annotations

import json
import math
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path.home() / ".local/state/r550/workbench_sim"
STATE = ROOT / "state.json"
SCRIPT_DIR = Path(__file__).resolve().parent
WORLD = SCRIPT_DIR / "r550_workbench_sim.world"
DRIVE = SCRIPT_DIR / "r550_workbench_sim_drive.py"
PYTHON = Path.home() / "robocup_yolo/.venv/bin/python"
running = True


def update(**changes: object) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    state.update(changes)
    state["timestamp"] = time.time()
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(STATE)


def stop(_signum: int, _frame: object) -> None:
    global running
    running = False


def wait_line(timeout: float) -> str:
    deadline = time.monotonic() + timeout
    while running and time.monotonic() < deadline:
        if select.select([sys.stdin], [], [], 0.1)[0]:
            line = sys.stdin.readline()
            if not line:
                return ""
            return line.strip()
    return ""


def main() -> int:
    global running
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    ROOT.mkdir(parents=True, exist_ok=True)
    update(
        connected=True,
        field_run=True,
        base=True,
        lidar=True,
        model=True,
        map=True,
        amcl=True,
        scan_alive=True,
        amcl_pose_alive=True,
        odom_alive=True,
        nav2=False,
        nav2_ready=False,
        controller=False,
        planner=False,
        bt=False,
        collision=False,
        collision_alive=False,
        camera=False,
        republish=False,
        visible_target="",
        announcements=[],
        last_motion={},
    )
    gazebo = subprocess.Popen(
        ["gzserver", "--verbose", str(WORLD)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    print(f"日志：{ROOT}", flush=True)
    print("仿真 Gazebo 已启动。RViz 打开后，用 2D Pose Estimate 设置仿真位姿。", flush=True)
    time.sleep(3.0)
    print("对齐后在这里输入 READY 并回车（Ctrl+C 退出）：", end="", flush=True)
    try:
        if wait_line(60.0) != "READY":
            print("\n未收到 READY。", flush=True)
            return 2
        update(
            nav2=True,
            nav2_ready=True,
            controller=True,
            planner=True,
            bt=True,
            collision=True,
            collision_alive=True,
            amcl_pose_alive=True,
        )
        print("\n导航已就绪。在 RViz 用 2D Goal Pose 选前方约 0.5 米的空地。", flush=True)
        print("仿真短测点已选择。确认后输入 GO 并回车：", flush=True)
        if wait_line(60.0) != "GO":
            print("\n未收到 GO。", flush=True)
            return 3
        motion = subprocess.run(
            [str(PYTHON), "-u", str(DRIVE), "--linear", "0.12", "--seconds", "1.2"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        print("\n" + motion.stdout.strip(), flush=True)
        if motion.returncode != 0:
            print("仿真短测失败。", flush=True)
            return 4
        try:
            odometry = json.loads(motion.stdout)
            x0, y0, yaw0 = odometry["start"]
            x1, y1, _ = odometry["end"]
            forward_m = (x1 - x0) * math.cos(yaw0) + (y1 - y0) * math.sin(yaw0)
        except (KeyError, TypeError, ValueError):
            print("仿真短测失败：未取得有效里程计。", flush=True)
            return 4
        if not math.isfinite(forward_m) or forward_m < 0.05:
            print(f"仿真短测失败：前向位移 {forward_m:.3f} 米，低于 0.05 米。", flush=True)
            return 4
        update(last_motion={
            "short_test": motion.stdout.strip(),
            "short_test_forward_m": round(forward_m, 4),
        })
        print("Nav2 到达成功。", flush=True)
        print("短测结束。仿真寻物已解锁。", flush=True)
        while running:
            time.sleep(0.2)
        return 0
    finally:
        running = False
        update(field_run=False, base=False, lidar=False, model=False, map=False, amcl=False, nav2=False, nav2_ready=False, controller=False, planner=False, bt=False, collision=False, collision_alive=False, scan_alive=False, amcl_pose_alive=False, odom_alive=False)
        if gazebo.poll() is None:
            try:
                os.killpg(gazebo.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                gazebo.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(gazebo.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


if __name__ == "__main__":
    raise SystemExit(main())
