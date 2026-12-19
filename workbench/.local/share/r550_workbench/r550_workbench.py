#!/usr/bin/env python3
"""R550 desktop workbench.

The application is an orchestration and monitoring layer. It does not publish
Twist commands directly. Motion is delegated to the existing field_run.py and
Nav2 safety stack, which must complete localization and the short motion test.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue
import json
import math
import os
import re
import signal
import select
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# opencv-python injects its own Qt plugin directory on import. Mixing that
# directory with system PyQt5 causes "Could not load the Qt platform plugin
# xcb". Restore the system Qt plugin paths before PyQt5 is imported.
os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = (
    "/usr/lib/x86_64-linux-gnu/qt5/plugins/platforms"
)
os.environ["QT_PLUGIN_PATH"] = "/usr/lib/x86_64-linux-gnu/qt5/plugins"

from PyQt5.QtCore import QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


HOME = Path.home()
SHARE = HOME / ".local/share/r550_dec09"
GENERAL_YOLO_MODEL = HOME / "robocup_yolo/yolo11s.pt"
TRAINED_YOLO_MODEL = HOME / "robocup_yolo/r550_7class_20261212.pt"
ROBOT_HOST = os.environ.get("R550_SSH_ALIAS", "r550")
SIMULATION = False
SIM_ROOT = HOME / ".local/state/r550/workbench_sim"
SIM_STATE = SIM_ROOT / "state.json"
SIM_LOCK = SIM_ROOT / "state.lock"
SIM_ASSET_ROOT = HOME / ".local/share/r550_workbench/sim_assets"
VISION_STATUS_FILE = Path("/tmp/r550_workbench_vision_status.json")
CONTROL_COMMAND_FILE = Path("/tmp/r550_workbench_command.json")
CONTROL_ACK_FILE = Path("/tmp/r550_workbench_command_ack.json")
UI_LOG_FILE = Path("/tmp/r550_workbench_ui.log")
SEARCH_RESULT_FILE = Path("/tmp/r550_workbench_search_result.json")
CRUISE_RESULT_FILE = Path("/tmp/r550_workbench_cruise_result.json")
REMOTE_MANAGER: RemoteLinkManager | None = None

sys.path.insert(0, str(SHARE))
sys.path.insert(0, str(HOME / "robocup_voice"))
from jpeg_wire import HEADER, MAX_JPEG  # noqa: E402
import voice_cache  # noqa: E402
from r550_workbench_contract import (  # noqa: E402
    ControlGates,
    StatusCache,
    control_gates,
    snapshot_from_legacy_status,
    snapshot_from_simulation_state,
)
from r550_remote_link import RemoteLinkManager  # noqa: E402
from r550_route_planner import MissionCommand, parse_mission_command  # noqa: E402
from competition_live import detect_target_lazy  # noqa: E402
from competition_postprocess import (  # noqa: E402
    COMPETITION_CLASSES,
    StableTargetVoter,
    is_floor_like_table,
)
from competition_target_guard import (  # noqa: E402
    GuardedTargetVoter,
    screen_target_candidate,
)


ROOMS = {
    "客厅": {"x": 0.350858986, "y": 3.15338254, "yaw": 90.0},
    "卧室": {"x": 1.519357085, "y": 8.271653175, "yaw": 67.4108},
    "书房": {"x": -3.540314913, "y": 4.291636944, "yaw": -115.5858},
    "餐厅": {"x": -1.792045474, "y": 8.956156731, "yaw": 56.3099},
}

CRUISE_ROOMS = (
    ("living_room", "客厅"),
    ("study", "书房"),
    ("dining_room", "餐厅"),
    ("bedroom", "卧室"),
)

OBJECTS = {
    "苹果": "apple",
    "杯子": "cup",
    "瓶子": "bottle",
    "书": "book",
    "手机": "cell phone",
    "遥控器": "remote",
    "香蕉": "banana",
    "橙子": "orange",
    "椅子": "chair",
    "桌子": "dining table",
    "电视": "tv",
    "人": "person",
    "键盘": "keyboard",
    "剪刀": "scissors",
    "鼠标": "mouse",
}

SEARCH_MIN_CONFIDENCE = 0.40
LIVE_AUDIO = Path(__file__).resolve().parent / "audio" / "yolo_live"
YOLO_NAMES_CN = {label: name for name, label in OBJECTS.items()}
try:
    YOLO_NAMES_CN.update(json.loads((LIVE_AUDIO / "labels.json").read_text(encoding="utf-8")))
except (OSError, ValueError):
    pass
USB_AUDIO_LOCK = threading.Lock()


class LiveAnnouncements:
    def __init__(self):
        self.seen = {}
        self.pending = {}

    def next_label(self, now, detections, busy, reserved=""):
        for item in sorted(detections, key=lambda d: -d["confidence"]):
            name = item["name"]
            if name not in YOLO_NAMES_CN or item["confidence"] < detection_confidence_threshold(name):
                continue
            if now - self.seen.get(name, -math.inf) >= 5.0:
                self.pending[name] = now
            self.seen[name] = now
        self.pending.pop(reserved, None)
        for label in list(self.pending):
            if now - self.seen[label] > 4.0:
                del self.pending[label]
            elif not busy:
                del self.pending[label]
                return label
        return ""


class YoloLogWindow:
    """Keep transient detections visible without logging every video frame."""
    def __init__(self):
        self.started = None
        self.scores = {}
        self.last_empty = None

    def collect(self, now, detections, fps):
        if self.started is None:
            self.started = now
        for item in detections:
            label = item["name"]
            self.scores[label] = max(self.scores.get(label, 0.), item["confidence"])
        if now - self.started < 1.0:
            return ""
        self.started = now
        if self.scores:
            summary = "，".join(
                f"{YOLO_NAMES_CN.get(label, label)} {score:.1%}"
                for label, score in sorted(self.scores.items(), key=lambda pair: -pair[1])
            )
            self.scores.clear()
            self.last_empty = None
        else:
            if self.last_empty is not None and now - self.last_empty < 5.0:
                return ""
            self.last_empty = now
            summary = "未检出目标"
        return f"[YOLO] {fps:.1f} FPS | 近 1 秒最高置信度 | {summary}"


TRAINED_CLASSES = frozenset(
    {"book", "orange", "banana", "apple", "keyboard", "scissors", "mouse"}
)


def detection_confidence_threshold(label: str) -> float:
    return SEARCH_MIN_CONFIDENCE if label in OBJECTS.values() else 0.80


MEASURES = {
    "苹果": "一个",
    "书": "一本",
    "橙子": "一个",
    "杯子": "一个",
    "香蕉": "一根",
    "键盘": "一个",
    "剪刀": "一把",
}

SEARCH_AUDIO_DIR = HOME / ".local/share/r550_workbench/audio/object_search_28"

STATE_OFF = "off"
STATE_GOOD = "good"
STATE_WARN = "warn"

COLORS = {
    STATE_OFF: "#667085",
    STATE_GOOD: "#31d784",
    STATE_WARN: "#f0bd4e",
}


def timestamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def write_status_json(path: Path, payload: dict[str, Any]) -> None:
    try:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError:
        pass


def read_sim_state() -> dict[str, Any]:
    try:
        return json.loads(SIM_STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}


def update_sim_state(**changes: Any) -> dict[str, Any]:
    SIM_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl

        SIM_LOCK.touch(exist_ok=True)
        lock = SIM_LOCK.open("r+")
        fcntl.flock(lock, fcntl.LOCK_EX)
    except (ImportError, OSError):
        fcntl = None
        lock = None
    try:
        state = read_sim_state()
        state.update(changes)
        state["timestamp"] = time.time()
        temporary = SIM_STATE.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(SIM_STATE)
        return state
    finally:
        if lock is not None:
            if fcntl is not None:
                fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()


def ssh_target_and_options() -> tuple[str, list[str]]:
    if REMOTE_MANAGER is not None and not SIMULATION:
        try:
            target = REMOTE_MANAGER.ssh_target()
            options = list(REMOTE_MANAGER.ssh_options())
            if target:
                return target, options
        except Exception:
            pass
    return ROBOT_HOST, []


def ssh_command(remote_command: str) -> list[str]:
    target, remote_options = ssh_target_and_options()
    return [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "ServerAliveInterval=5",
        "-o",
        "ServerAliveCountMax=2",
        *remote_options,
        target,
        remote_command,
    ]


def run_ssh(command: str, timeout: float = 12.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ssh_command(command),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def room_survey(text):
    match = re.fullmatch(
        r"(?:机器人)?(?:请|帮我|我要|我想|请帮我)?(?:前往|去|到|去往)?"
        r"(客厅|书房|卧室|餐厅)(?:里|里面)?(?:寻找|寻物|找|搜索|搜寻)"
        r"(?:一下)?(?:所有物品|所有物体|全部物品|物品|物体|东西)?[。！!，,]?",
        re.sub(r"\s+", "", text))
    if match:
        room = match[1]
        return MissionCommand(kind="search", raw=text, room=room, object_cn="全部物品",
                              object_en="", label=f"{room}全物品寻物（两圈）")


def parse_task(text: str) -> tuple[str, MissionCommand]:
    survey = room_survey(text)
    if survey:
        return "search", survey
    command = parse_mission_command(text, rooms=ROOMS, objects=OBJECTS)
    return command.kind, command


HERE = re.compile(r"这里|这儿|本房间|当前房间|同一(?:个)?房间|原地")


def search_steps(text: str, previous: str = "") -> list[MissionCommand]:
    """Keep the caller's order. A bare list of rooms shares the next object."""
    survey = room_survey(text)
    if survey:
        return [survey]
    text = re.sub(r"\s+", "", text).replace("机器人", "")
    if not text or any(word in text for word in ("不要", "取消", "停止", "别去", "不去", "不用")):
        raise ValueError("请输入要执行的寻物任务，例如“去书房找书”。")
    pattern = "|".join([*ROOMS, HERE.pattern, *sorted(OBJECTS, key=len, reverse=True)])
    result, waiting = [], []
    current = previous
    for token in re.findall(pattern, text):
        if token in ROOMS or HERE.fullmatch(token):
            room = token if token in ROOMS else current
            if not room:
                raise ValueError("尚无已确认的房间，请明确指定房间。")
            current = room
            waiting.append((room, token))
        else:
            if not waiting and not current:
                raise ValueError("请先说房间，再说物品，例如“去客厅找苹果”。")
            for room, source in waiting or [(current, "这里")]:
                result.append(MissionCommand(kind="search", raw=f"在{source}找{token}",
                              room=room, object_cn=token, object_en=OBJECTS[token],
                              label=f"{room}寻找{token}"))
            waiting.clear()
    if waiting or not result:
        raise ValueError("每站都需要指定物品，例如“客厅找苹果，再去书房找书”。")
    return result


def search_sentence(room: str, object_cn: str) -> str:
    if object_cn not in MEASURES and OBJECTS.get(object_cn) in voice_cache.OBJECTS:
        return voice_cache.detection(room, OBJECTS[object_cn])
    measure = MEASURES.get(object_cn, "")
    return f"我在{room}找到了{measure}{object_cn}。"


def search_audio_path(room: str, object_cn: str) -> Path:
    rooms = ("客厅", "卧室", "书房", "餐厅")
    competition_objects = ("苹果", "书", "橙子", "杯子", "香蕉", "键盘", "剪刀")
    if room not in rooms or object_cn not in OBJECTS:
        return Path()
    if object_cn == "鼠标":
        return SEARCH_AUDIO_DIR.parent / "search_mouse" / f"{room}.mp3"
    if object_cn not in competition_objects:
        return voice_cache.voice._cache_path(search_sentence(room, object_cn))
    index = rooms.index(room) * len(competition_objects) + competition_objects.index(object_cn) + 1
    return SEARCH_AUDIO_DIR / f"{index:02d}_{room}_{object_cn}.mp3"


def recognition_audio(label: str, room: str = "") -> tuple[Path, str]:
    name = YOLO_NAMES_CN[label]
    if room not in ROOMS:
        return LIVE_AUDIO / (name + ".wav"), f"我寻找到了{name}。"
    if name in OBJECTS:
        recording = search_audio_path(room, name)
        if recording.is_file() and recording.stat().st_size:
            return recording, search_sentence(room, name)
    path = LIVE_AUDIO.parent / "yolo_rooms" / room / (name + ".wav")
    if name == "人":
        return path, f"我在{room}发现有人。"
    unit = MEASURES.get(name, voice_cache.MEASURE.get(label, "一个" if name in OBJECTS else ""))
    return path, f"我在{room}找到了{unit}{name}。"


def play_search_usb(path: Path) -> None:
    """Keep search audio on the wired robot link even in Wi-Fi camera mode."""
    with USB_AUDIO_LOCK:
        _play_usb_audio(path)


def _play_usb_audio(path: Path) -> None:
    pcm = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
         "-f", "s16le", "-ar", "48000", "-ac", "2", "-"],
        capture_output=True, check=True, timeout=30,
    ).stdout
    if not pcm:
        raise RuntimeError(f"空录音 {path.name}")
    result = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
         "r550-usb", "aplay -q -D plughw:CARD=Device,DEV=0 -t raw -f S16_LE -r 48000 -c 2"],
        input=pcm, capture_output=True, timeout=30,
    )
    if result.returncode:
        raise RuntimeError("USB 播放失败，检查小车 USB 连接及声卡 " +
                           result.stderr.decode(errors="replace").strip()[-200:])


def load_room_coordinates() -> dict[str, dict[str, float]]:
    path = HOME / "robocup_nav/waypoints/rooms.json"
    rooms = {name: dict(value) for name, value in ROOMS.items()}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        unit = data.get("yaw_unit", "degrees")
        by_name = {item["name"]: item for item in data.get("rooms", {}).values()}
        for name in rooms:
            item = by_name.get(name)
            if item is None:
                continue
            yaw = float(item["yaw"])
            if unit == "radians":
                yaw = math.degrees(yaw)
            rooms[name] = {
                "x": float(item["x"]),
                "y": float(item["y"]),
                "yaw": yaw,
            }
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return rooms


REMOTE_STATUS_SCRIPT = r"""
source /opt/ros/humble/setup.bash
source "$HOME/wheeltec_ros2/install/setup.bash"
export ROS_DOMAIN_ID=186 ROS_LOCALHOST_ONLY=1
printf 'host=%s\n' "$(hostname)"
probe() {
  if pgrep -f "$1" >/dev/null 2>&1; then
    printf '%s=1\n' "$2"
  else
    printf '%s=0\n' "$2"
  fi
}
probe '[a]stra_camera_node' camera
probe '[i]mage_transport.*republish' republish
probe '[w]heeltec_robot_node' base
probe '[l]slidar_driver_node' lidar
probe '[a]mcl' amcl
probe '[m]ap_server' map
probe '[c]ontroller_server' controller
probe '[p]lanner_server' planner
probe '[b]t_navigator' bt
probe '[c]ollision_monitor' collision
probe '[f]ield_run.py' field_run
probe '[r]550_yolo_' remote_yolo
probe_topic() {
  topic="$1"
  key="$2"
  process_pattern="$3"
  if pgrep -f "$process_pattern" >/dev/null 2>&1 && \
     timeout 1 ros2 topic echo "$topic" --once --field header >/dev/null 2>&1; then
    printf '%s=1\n' "$key"
  else
    printf '%s=0\n' "$key"
  fi
}
probe_topic /scan scan_alive '[l]slidar_driver_node' &
probe_topic /amcl_pose amcl_pose_alive '[a]mcl' &
probe_topic /odom_combined odom_alive '[w]heeltec_robot_node' &
wait
if pgrep -f '[c]ontroller_server' >/dev/null 2>&1 && \
   pgrep -f '[p]lanner_server' >/dev/null 2>&1 && \
   pgrep -f '[b]t_navigator' >/dev/null 2>&1; then
  printf 'nav2_ready=1\n'
else
  printf 'nav2_ready=0\n'
fi
if pgrep -f '[c]ollision_monitor' >/dev/null 2>&1; then
  printf 'collision_alive=1\n'
else
  printf 'collision_alive=0\n'
fi
"""


class StatusPoller(QThread):
    status = pyqtSignal(dict)

    def __init__(self) -> None:
        super().__init__()
        self.running = True
        self.force = threading.Event()
        self.paused = threading.Event()
        self.proc: subprocess.Popen[str] | None = None

    def request_refresh(self) -> None:
        self.force.set()

    def stop(self) -> None:
        self.running = False
        self.force.set()
        proc = self.proc
        if proc is not None and proc.poll() is None:
            proc.terminate()

    def set_paused(self, paused: bool) -> None:
        if paused:
            self.paused.set()
        else:
            self.paused.clear()
            self.force.set()

    def run(self) -> None:
        while self.running:
            if self.paused.is_set():
                self.paused.wait(0.2)
                continue
            result: dict[str, Any] = {
                "connected": False,
                "timestamp": time.time(),
                "error": "",
            }
            if SIMULATION:
                state = read_sim_state()
                if state:
                    result.update(state)
                    result["connected"] = True
                else:
                    result["error"] = "仿真状态尚未建立"
                self.status.emit(result)
                self.force.wait(timeout=1.0)
                self.force.clear()
                continue
            remote = (
                "source /opt/ros/humble/setup.bash; "
                'source "$HOME/wheeltec_ros2/install/setup.bash"; '
                "export ROS_DOMAIN_ID=186 ROS_LOCALHOST_ONLY=1; "
                "exec python3 -u "
                '"$HOME/.local/share/r550_dec09/field/r550_status_probe.py" '
                "--stream --interval 0.5"
            )
            try:
                self.proc = subprocess.Popen(
                    ssh_command(remote),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
                assert self.proc.stdout is not None
                while self.running and not self.paused.is_set():
                    ready, _, _ = select.select([self.proc.stdout], [], [], 1.0)
                    if ready:
                        line = self.proc.stdout.readline()
                        if not line:
                            break
                        try:
                            payload = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        result.update(payload)
                        result["connected"] = bool(payload.get("connected"))
                        result["error"] = ""
                        self.status.emit(result)
                    if self.proc.poll() is not None:
                        break
            except OSError as exc:
                result["error"] = str(exc)
            finally:
                proc = self.proc
                self.proc = None
                if proc is not None and proc.poll() is None:
                    proc.terminate()
            if self.running and not self.paused.is_set():
                self.status.emit(result)
                self.force.wait(timeout=1.5)
                self.force.clear()


class FieldRunner(QThread):
    line = pyqtSignal(str)
    phase = pyqtSignal(str)
    exited = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self.proc: subprocess.Popen[str] | None = None
        self.write_lock = threading.Lock()
        self.stopping = False

    def send(self, text: str) -> bool:
        with self.write_lock:
            if self.proc is None or self.proc.poll() is not None:
                return False
            try:
                self.proc.stdin.write(text.rstrip("\n") + "\n")
                self.proc.stdin.flush()
                return True
            except (OSError, ValueError):
                return False

    def stop(self) -> None:
        self.stopping = True
        with self.write_lock:
            proc = self.proc
        if proc is not None and proc.poll() is None:
            if SIMULATION:
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
                return
            try:
                proc.stdin.write("\x03")
                proc.stdin.flush()
            except (OSError, ValueError):
                pass

    def run(self) -> None:
        if SIMULATION:
            command = [
                str(HOME / "robocup_yolo/.venv/bin/python"),
                "-u",
                str(HOME / ".local/share/r550_workbench/r550_workbench_sim_field.py"),
            ]
        else:
            try:
                self.phase.emit("starting")
                self.line.emit("正在同步新版车端短测脚本。")
                update = subprocess.run(
                    [str(HOME / ".local/bin/r550-field-update")],
                    capture_output=True,
                    text=True,
                    timeout=35,
                    check=False,
                )
                for text in (update.stdout + update.stderr).splitlines():
                    if text.strip():
                        self.line.emit(text.strip())
                if update.returncode != 0:
                    self.line.emit("车端短测脚本更新失败，导航栈未启动。")
                    self.phase.emit("error")
                    self.exited.emit(update.returncode)
                    return
            except (OSError, subprocess.TimeoutExpired) as exc:
                self.line.emit(f"车端短测脚本更新失败：{exc}")
                self.phase.emit("error")
                self.exited.emit(-1)
                return
            command = [str(HOME / ".local/bin/r550-field-run")]
        try:
            self.proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            self.phase.emit("starting")
            assert self.proc.stdout is not None
            for raw_line in self.proc.stdout:
                text = raw_line.rstrip()
                if not text:
                    continue
                self.line.emit(text)
                if "RViz 打开后" in text:
                    self.phase.emit("awaiting_ready")
                elif "输入 READY" in text:
                    self.phase.emit("awaiting_ready")
                elif "导航已就绪" in text:
                    self.phase.emit("awaiting_short_goal")
                elif "输入 GO" in text:
                    self.phase.emit("short_confirm")
                elif "短测结束" in text:
                    self.phase.emit("ready")
                elif "输入 EXIT" in text:
                    self.phase.emit("return_confirm")
                elif "流程停止" in text:
                    self.phase.emit("error")
            code = self.proc.wait()
            self.exited.emit(code)
        except Exception as exc:
            self.line.emit(f"启动导航栈失败：{exc}")
            self.phase.emit("error")
            self.exited.emit(-1)


class VisionStopWorker(QThread):
    log = pyqtSignal(str)
    completed = pyqtSignal(int)

    def run(self) -> None:
        command = (
            'bash "$HOME/.local/share/r550_dec09/field/r550_camera_loop.sh" '
            "stop; "
            'python3 "$HOME/robocup_nav/scripts/r550_robot_service.py" '
            "stop republish; "
            'python3 "$HOME/robocup_nav/scripts/r550_robot_service.py" '
            "stop camera"
        )
        try:
            proc = run_ssh(command, timeout=25)
            output = (proc.stdout + proc.stderr).strip()
            for line in output.splitlines()[-8:]:
                self.log.emit(f"[相机清理] {line}")
            self.completed.emit(proc.returncode)
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.log.emit(f"停止车端相机服务失败：{exc}")
            self.completed.emit(-1)


class RemoteLinkWorker(QThread):
    result = pyqtSignal(dict)

    def __init__(self, manager: RemoteLinkManager, action: str) -> None:
        super().__init__()
        self.manager = manager
        self.action = action

    def run(self) -> None:
        try:
            if self.action == "start":
                self.result.emit(self.manager.start_provider())
            elif self.action == "stop":
                self.result.emit(self.manager.stop_provider())
            else:
                self.result.emit(self.manager.get_status())
        except Exception as exc:
            self.result.emit(
                {
                    "state": STATE_WARN,
                    "message": f"远程链路异常，已保持直连：{exc}",
                    "fallback_active": True,
                }
            )


class CameraYolo(QThread):
    frame_ready = pyqtSignal(QImage, list, float)
    state = pyqtSignal(str, str)
    log = pyqtSignal(str)
    target_confirmed = pyqtSignal(str, float)

    def __init__(self) -> None:
        super().__init__()
        self.running = True
        self.stop_event = threading.Event()
        self.camera_frames = threading.Event()
        self.lock = threading.Lock()
        self.target = ""
        self.recent_target: dict[str, tuple[float, float]] = {}
        self.search_hits: dict[str, tuple[float, float]] = {}
        self.survey_since = math.inf
        self.survey_hits = {}
        self.last_inference = 0.
        self.confirmed_target: dict[str, tuple[float, float]] = {}
        self.voter = StableTargetVoter()
        self.guarded_voter = GuardedTargetVoter()
        self.trained_voter = StableTargetVoter(window_frames=12, minimum_duration_s=0.65)
        self.general_model: Any = None
        self.trained_model: Any = None
        self.last_confirmed_emit = ""
        self.proc: subprocess.Popen[bytes] | None = None

    def set_target(self, english_name: str) -> None:
        with self.lock:
            self.target = english_name
            self.search_hits.clear()
            self.recent_target.clear()
            self.confirmed_target.clear()
            self.voter.reset(english_name)
            self.guarded_voter.reset(english_name)
            self.trained_voter.reset(english_name)
            self.last_confirmed_emit = ""

    def record_search_frame(self, target, received, detections):
        with self.lock:
            self.last_inference = received
            if not target and received >= self.survey_since and time.monotonic() - received <= 1.8:
                for item in detections:
                    name, score = item["name"], item["confidence"]
                    if name in YOLO_NAMES_CN and SEARCH_MIN_CONFIDENCE <= score <= 1.:
                        self.survey_hits[name] = max(score, self.survey_hits.get(name, 0.))
        if not target:
            return
        score = max((d["confidence"] for d in detections if d["name"] == target), default=0.)
        if not detection_confidence_threshold(target) <= score <= 1.:
            return
        with self.lock:
            if target == self.target:
                self.search_hits[target] = (received, score)

    def search_score(self, target, since):
        with self.lock:
            hit = self.search_hits.get(target)
            if hit and self.target == target and hit[0] >= since and time.monotonic() - hit[0] <= 1.8:
                return hit[1]
        return None

    def target_seen(self, seconds: float = 2.0, minimum_conf: float = 0.0) -> tuple[bool, float]:
        with self.lock:
            item = self.confirmed_target.get(self.target)
        if item is None:
            return False, 0.0
        seen_at, confidence = item
        return (
            time.monotonic() - seen_at <= seconds and confidence >= minimum_conf,
            confidence,
        )

    def stop(self) -> None:
        self.running = False
        self.stop_event.set()
        proc = self.proc
        if proc is not None and proc.poll() is None:
            proc.terminate()

    def _start_vision_service(self) -> bool:
        remote = 'bash "$HOME/.local/share/r550_dec09/field/r550_camera_loop.sh" start'
        try:
            proc = run_ssh(remote, timeout=12)
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.state.emit(STATE_WARN, "启动失败")
            self.log.emit(f"相机启动失败：{exc}")
            return False
        output = (proc.stdout + proc.stderr).strip()
        for line in output.splitlines()[-4:]:
            self.log.emit(f"[相机] {line}")
        if proc.returncode != 0:
            return False
        return True

    def _stop_vision_service(self) -> None:
        command = (
            'bash "$HOME/.local/share/r550_dec09/field/r550_camera_loop.sh" '
            "stop; "
            'python3 "$HOME/robocup_nav/scripts/r550_robot_service.py" '
            "stop republish; "
            'python3 "$HOME/robocup_nav/scripts/r550_robot_service.py" '
            "stop camera"
        )
        try:
            proc = run_ssh(command, timeout=25)
            if proc.returncode != 0:
                self.log.emit("车端相机清理返回非零；可能由其他程序管理。")
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.log.emit(f"车端相机清理失败：{exc}")

    def _load_yolo_models(self, imgsz: int, *, load_trained: bool = True) -> None:
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
        probe = np.zeros((300, 400, 3), dtype=np.uint8)
        self.general_model = YOLO(str(GENERAL_YOLO_MODEL))
        self.general_model.predict(probe, device="cpu", imgsz=imgsz, verbose=False)
        self.log.emit(f"通用 YOLO 已加载：{GENERAL_YOLO_MODEL.name}")
        if not load_trained:
            return
        try:
            trained = YOLO(str(TRAINED_YOLO_MODEL))
            if set(trained.names.values()) != TRAINED_CLASSES:
                raise ValueError(f"七类模型标签不匹配：{trained.names}")
            trained.predict(probe, device="cpu", imgsz=320, verbose=False)
        except Exception as exc:
            self.log.emit(f"七类 YOLO 不可用，当前使用通用模型：{exc}")
        else:
            self.trained_model = trained
            self.log.emit(f"七类 YOLO 已加载：{TRAINED_YOLO_MODEL.name}")

    def _uses_trained_model(self, target: str) -> bool:
        return self.trained_model is not None and target in TRAINED_CLASSES

    def _detect_objects(
        self, frame: np.ndarray, imgsz: int, *, trained: bool = False, live_guards: bool = False
    ) -> list[dict[str, Any]]:
        model = self.trained_model if trained else self.general_model
        # YOLO uses a strict cutoff. Apply the inclusive threshold below.
        result = model.predict(frame, device="cpu", imgsz=imgsz,
                               conf=SEARCH_MIN_CONFIDENCE - 1e-6, verbose=False)[0]
        boxes = result.boxes
        if boxes is None:
            return []
        detections = []
        for coords, cls, confidence in zip(
            boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()
        ):
            name = result.names[int(cls)]
            if trained != self._uses_trained_model(name):
                continue
            threshold = (SEARCH_MIN_CONFIDENCE if math.isfinite(self.survey_since)
                         else detection_confidence_threshold(name))
            if confidence < threshold:
                continue
            if live_guards and name in ("dining table", "chair", "person"):
                if name == "dining table" and confidence < 0.90 and is_floor_like_table(frame, coords):
                    continue
                if not screen_target_candidate(
                    frame, name, coords, confidence, minimum_confidence=SEARCH_MIN_CONFIDENCE
                ).accepted:
                    continue
            detections.append({
                "name": name,
                "confidence": confidence,
                "box": tuple(int(value) for value in coords),
            })
        return detections

    def _confirm_trained_target(
        self, target: str, detections: list[dict[str, Any]]
    ) -> None:
        score = max(
            (item["confidence"] for item in detections if item["name"] == target),
            default=0.0,
        )
        now = time.monotonic()
        with self.lock:
            if target != self.target:
                return
            if not score:
                self.trained_voter.reset(target)
                self.confirmed_target.pop(target, None)
                self.last_confirmed_emit = ""
                return
            vote = self.trained_voter.update(target, True, score, timestamp=now)
            if not vote.confirmed:
                return
            self.confirmed_target[target] = (now, vote.score)
            if target == self.last_confirmed_emit:
                return
            self.last_confirmed_emit = target
        self.target_confirmed.emit(target, vote.score)
        self.log.emit(f"七类 YOLO 目标确认：{target} score={vote.score:.3f}")

    def _competition_confirm(
        self,
        model: Any,
        frame: np.ndarray,
        target: str,
    ) -> tuple[bool, float]:
        live = detect_target_lazy(
            model=model,
            image=frame,
            image_path="live_frame",
            target=target,
            minimum_confidence_for_class=detection_confidence_threshold,
        )
        vote = self.voter.update(
            target=target,
            accepted=live.decision.accepted,
            score=live.decision.score,
        )
        now = time.monotonic()
        if vote.confirmed:
            with self.lock:
                self.confirmed_target[target] = (now, vote.score)
            if target != self.last_confirmed_emit:
                self.last_confirmed_emit = target
                self.target_confirmed.emit(target, vote.score)
                self.log.emit(
                    f"竞赛目标确认：{target} score={vote.score:.3f}, "
                    f"views={len(live.predictions_by_variant)}, "
                    f"escalated={live.escalated}"
                )
            return True, vote.score
        with self.lock:
            previous = self.confirmed_target.get(target)
            if previous is None or now - previous[0] > 1.8:
                self.confirmed_target.pop(target, None)
                self.last_confirmed_emit = ""
        return False, vote.score

    def _record_vision_state(
        self,
        frames: int,
        detections: list[dict[str, Any]],
        fps: float,
        target: str,
    ) -> None:
        try:
            with self.lock:
                confirmed = target in self.confirmed_target
            payload = {
                "updated_at": time.time(),
                "frames": frames,
                "detections": len(detections),
                "fps": round(fps, 3),
                "target": target,
                "target_confirmed": confirmed,
                "general_model": GENERAL_YOLO_MODEL.name,
                "trained_model": TRAINED_YOLO_MODEL.name if self.trained_model is not None else None,
                "target_model": (
                    TRAINED_YOLO_MODEL.name if self._uses_trained_model(target)
                    else GENERAL_YOLO_MODEL.name if target else None
                ),
            }
            temporary = VISION_STATUS_FILE.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False),
                encoding="utf-8",
            )
            temporary.replace(VISION_STATUS_FILE)
        except OSError:
            pass

    @staticmethod
    def _annotate(frame: np.ndarray, detections: list[dict[str, Any]], target: str, fps: float) -> np.ndarray:
        rendered = frame.copy()
        height, width = rendered.shape[:2]
        for item in detections:
            x1, y1, x2, y2 = item["box"]
            is_target = item["name"] == target
            color = (75, 176, 255) if is_target else (102, 218, 92)
            cv2.rectangle(rendered, (x1, y1), (x2, y2), color, 2)
            label = f"{item['name']} {item['confidence']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            cv2.rectangle(rendered, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), color, -1)
            cv2.putText(
                rendered,
                label,
                (x1 + 4, max(14, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (20, 25, 34),
                1,
                cv2.LINE_AA,
            )
        cv2.rectangle(rendered, (0, 0), (width, 34), (12, 18, 27), -1)
        hud = f"YOLO11s  {fps:4.1f} FPS   target: {target or 'all'}"
        cv2.putText(
            rendered,
            hud,
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 228, 238),
            1,
            cv2.LINE_AA,
        )
        return rendered

    def run(self) -> None:
        self.state.emit(STATE_WARN, "加载中")
        self.log.emit("正在启动车端相机和图像压缩服务。")
        if not self._start_vision_service():
            self.state.emit(STATE_WARN, "相机异常")
            return
        self.log.emit("车端图像服务已响应，正在加载 YOLO。")
        try:
            self._load_yolo_models(imgsz=320)
        except Exception as exc:
            self.state.emit(STATE_WARN, "模型异常")
            self.log.emit(f"YOLO 初始化失败：{exc}")
            self._stop_vision_service()
            return

        remote = (
            "source /opt/ros/humble/setup.bash; "
            "source \"$HOME/wheeltec_ros2/install/setup.bash\"; "
            "export ROS_DOMAIN_ID=186 ROS_LOCALHOST_ONLY=1; "
            'exec python3 -u "$HOME/.local/share/r550_dec09/jpeg_sender.py"'
        )
        try:
            self.proc = subprocess.Popen(
                ssh_command(remote),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            self.state.emit(STATE_WARN, "视频管道异常")
            self.log.emit(f"视频管道启动失败：{exc}")
            self._stop_vision_service()
            return

        self.log.emit("YOLO 已加载，正在接收小车摄像头画面。")
        assert self.proc.stdout is not None
        confirmed_label = ""
        preview: dict[bool, tuple[float, list[dict[str, Any]]]] = {}
        frame_times: list[float] = []
        stream_ready = False
        frame_count = 0
        frame_condition = threading.Condition()
        latest_frame: np.ndarray | None = None
        latest_sequence = 0
        latest_received = 0.
        processed_sequence = 0
        reader_error: BaseException | None = None

        def read_frames() -> None:
            nonlocal latest_frame, latest_sequence, latest_received, reader_error
            assert self.proc is not None and self.proc.stdout is not None
            try:
                while self.running and not self.stop_event.is_set():
                    header = self.proc.stdout.read(HEADER.size)
                    if len(header) != HEADER.size:
                        raise EOFError("视频流已断开")
                    _stamp_ns, frame_len, size = HEADER.unpack(header)
                    if frame_len > 256 or not 0 < size <= MAX_JPEG:
                        raise ValueError("视频帧头无效")
                    if self.proc.stdout.read(frame_len) is None:
                        raise EOFError("视频帧元数据读取失败")
                    payload = self.proc.stdout.read(size)
                    received = time.monotonic()
                    if len(payload) != size:
                        raise EOFError("视频帧数据读取不完整")
                    decoded = cv2.imdecode(
                        np.frombuffer(payload, dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                    if decoded is None:
                        continue
                    with frame_condition:
                        # Keep only the newest decoded frame. YOLO inference is
                        # slower than the network stream; consuming stale frames
                        # would build an increasing delay.
                        latest_frame = decoded
                        latest_received = received
                        latest_sequence += 1
                        frame_condition.notify_all()
                    if not self.camera_frames.is_set():
                        self.camera_frames.set()
            except BaseException as exc:
                with frame_condition:
                    reader_error = exc
                    frame_condition.notify_all()

        reader = threading.Thread(target=read_frames, daemon=True)
        reader.start()
        try:
            while self.running and not self.stop_event.is_set():
                with frame_condition:
                    while (
                        latest_sequence == processed_sequence
                        and reader_error is None
                        and self.running
                        and not self.stop_event.is_set()
                    ):
                        frame_condition.wait(timeout=0.25)
                    if reader_error is not None:
                        raise reader_error
                    if latest_frame is None:
                        continue
                    frame = latest_frame.copy()
                    received_at = latest_received
                    processed_sequence = latest_sequence
                if not stream_ready:
                    stream_ready = True
                    self.state.emit(STATE_GOOD, "运行中")
                with self.lock:
                    target = self.target
                trained = self._uses_trained_model(target) if target else (
                    self.trained_model is not None and frame_count % 2 == 1
                )
                started = time.monotonic()
                detections = self._detect_objects(frame, imgsz=320, trained=trained, live_guards=True)
                self.record_search_frame(target, received_at, detections)
                for item in detections:
                    if item["name"] in OBJECTS.values():
                        self.recent_target[item["name"]] = (time.monotonic(), item["confidence"])

                with self.lock:
                    target_changed = target != self.target
                if target_changed:
                    confirmed_label = ""
                elif self._uses_trained_model(target):
                    self._confirm_trained_target(target, detections)
                elif target in COMPETITION_CLASSES:
                    self._competition_confirm(self.general_model, frame, target)
                else:
                    guarded_candidates = []
                    for item in detections:
                        if item["name"] != target:
                            continue
                        try:
                            guard = screen_target_candidate(
                                frame,
                                target,
                                item["box"],
                                item["confidence"],
                            )
                        except ValueError:
                            continue
                        if guard.accepted:
                            guarded_candidates.append((guard, item))
                    best = max(
                        guarded_candidates,
                        key=lambda pair: pair[0].score,
                        default=None,
                    )
                    confidence = best[0].score if best else 0.0
                    vote = self.guarded_voter.update(
                        target,
                        best is not None,
                        confidence,
                    )
                    current_label = target if vote.confirmed else ""
                    now = time.monotonic()
                    if current_label:
                        with self.lock:
                            self.confirmed_target[current_label] = (now, confidence)
                        if current_label != confirmed_label:
                            self.target_confirmed.emit(current_label, confidence)
                            confirmed_label = current_label
                    else:
                        confirmed_label = ""
                        with self.lock:
                            if target:
                                self.confirmed_target.pop(target, None)

                completed = time.monotonic()
                if target or target_changed:
                    preview.clear()
                else:
                    preview[trained] = (started, detections)
                    other = preview.get(not trained)
                    if other is not None and completed - other[0] <= 0.25:
                        detections = detections + other[1]
                frame_count += 1
                frame_times.append(completed)
                frame_times = frame_times[-20:]
                fps = (
                    (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                    if len(frame_times) >= 2 and frame_times[-1] > frame_times[0]
                    else 0.0
                )
                rendered = self._annotate(frame, detections, target, fps)
                self._record_vision_state(frame_count, detections, fps, target)
                rgb = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)
                qimage = QImage(
                    rgb.data,
                    rgb.shape[1],
                    rgb.shape[0],
                    rgb.strides[0],
                    QImage.Format_RGB888,
                ).copy()
                self.frame_ready.emit(qimage, detections, fps)
                if not self.camera_frames.is_set():
                    self.camera_frames.set()
                remaining = 1.0 / 8.0 - (time.monotonic() - started)
                if remaining > 0:
                    time.sleep(remaining)
        except Exception as exc:
            if self.running:
                self.state.emit(STATE_WARN, "视频中断")
                self.log.emit(f"YOLO 视频停止：{exc}")
                self._stop_vision_service()
        finally:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
            reader.join(timeout=2.0)
            self.state.emit(STATE_OFF, "未启动")


class SimulationCameraYolo(CameraYolo):
    ASSETS = {
        "apple": "apple.jpg",
        "book": "book.jpg",
        "orange": "orange.jpg",
        "cup": "cup.jpg",
        "banana": "banana.jpg",
        "keyboard": "keyboard.jpg",
        "scissors": "scissors.jpg",
    }

    @staticmethod
    def _fit_frame(image: np.ndarray) -> np.ndarray:
        scale = min(640 / image.shape[1], 480 / image.shape[0])
        resized = cv2.resize(
            image,
            (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
        canvas = np.full((480, 640, 3), 13, dtype=np.uint8)
        y = (480 - resized.shape[0]) // 2
        x = (640 - resized.shape[1]) // 2
        canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        return canvas

    def run(self) -> None:
        self.state.emit(STATE_WARN, "仿真加载中")
        self.log.emit("仿真模式：加载 YOLO 和物品样图。")
        try:
            self._load_yolo_models(imgsz=416, load_trained=False)
        except Exception as exc:
            self.state.emit(STATE_WARN, "仿真模型异常")
            self.log.emit(f"仿真 YOLO 初始化失败：{exc}")
            return

        update_sim_state(camera=True, republish=True)
        self.state.emit(STATE_WARN, "等待仿真画面")
        consecutive = 0
        last_label = ""
        stable_since = 0.0
        confirmed_label = ""
        frame_times: list[float] = []
        stream_ready = False
        frame_count = 0
        try:
            while self.running and not self.stop_event.is_set():
                with self.lock:
                    target = self.target
                state = read_sim_state()
                visible = bool(target) and state.get("visible_target") == target
                asset = SIM_ASSET_ROOT / self.ASSETS.get(target, "")
                frame = None
                if visible and asset.is_file():
                    frame = cv2.imread(str(asset), cv2.IMREAD_COLOR)
                if frame is None:
                    frame = np.full((480, 640, 3), 13, dtype=np.uint8)
                    label = "SIM CAMERA - waiting for target view"
                    cv2.putText(
                        frame,
                        label,
                        (82, 240),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.72,
                        (180, 194, 210),
                        2,
                        cv2.LINE_AA,
                    )
                frame = self._fit_frame(frame)
                started = time.monotonic()
                detections = self._detect_objects(frame, imgsz=416)
                self.record_search_frame(target, started, detections)
                with self.lock:
                    for item in detections:
                        if item["name"] in OBJECTS.values():
                            self.recent_target[item["name"]] = (time.monotonic(), item["confidence"])
                if target in COMPETITION_CLASSES:
                    self._competition_confirm(self.general_model, frame, target)
                else:
                    target_item = max(
                        (item for item in detections if item["name"] == target),
                        key=lambda item: item["confidence"],
                        default=None,
                    )
                    current_label = target if target_item else ""
                    now = time.monotonic()
                    if current_label and current_label == last_label:
                        consecutive += 1
                    else:
                        consecutive = 1 if current_label else 0
                        last_label = current_label
                        stable_since = now
                    if (
                        current_label
                        and consecutive >= 3
                        and now - stable_since >= 0.65
                    ):
                        confidence = target_item["confidence"]
                        with self.lock:
                            self.confirmed_target[current_label] = (now, confidence)
                        if current_label != confirmed_label:
                            self.target_confirmed.emit(current_label, confidence)
                            confirmed_label = current_label
                    elif not current_label:
                        with self.lock:
                            if target:
                                previous = self.confirmed_target.get(target)
                                if previous is None or now - previous[0] > 1.8:
                                    self.confirmed_target.pop(target, None)
                                    confirmed_label = ""

                completed = time.monotonic()
                frame_count += 1
                frame_times.append(completed)
                frame_times = frame_times[-20:]
                fps = (
                    (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                    if len(frame_times) >= 2 and frame_times[-1] > frame_times[0]
                    else 0.0
                )
                rendered = self._annotate(frame, detections, target, fps)
                self._record_vision_state(frame_count, detections, fps, target)
                rgb = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)
                qimage = QImage(
                    rgb.data,
                    rgb.shape[1],
                    rgb.shape[0],
                    rgb.strides[0],
                    QImage.Format_RGB888,
                ).copy()
                self.frame_ready.emit(qimage, detections, fps)
                if not stream_ready:
                    stream_ready = True
                    self.camera_frames.set()
                    self.state.emit(STATE_GOOD, "仿真运行中")
                remaining = 1.0 / 6.0 - (time.monotonic() - started)
                if remaining > 0:
                    time.sleep(remaining)
        except Exception as exc:
            self.state.emit(STATE_WARN, "仿真视频异常")
            self.log.emit(f"仿真视觉失败：{exc}")
        finally:
            update_sim_state(camera=False, republish=False)
            self.state.emit(STATE_OFF, "未启动")


class CruiseTask(QThread):
    """Drive the car-side four-room mission with one persistent Nav2 client."""

    log = pyqtSignal(str)
    progress = pyqtSignal(dict)
    finished_with = pyqtSignal(str)

    def __init__(self, include_exit: bool, resume: bool = False) -> None:
        super().__init__()
        self.resume = resume
        # The competition mission always ends at P9. Keep the parameter for
        # compatibility with the workbench's existing task dispatch.
        self.include_exit = include_exit
        self.stop_event = threading.Event()
        self.proc: subprocess.Popen[str] | None = None

    def stop(self) -> None:
        self.stop_event.set()
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass

    def _write_result(self, status: str, **payload: Any) -> None:
        write_status_json(
            CRUISE_RESULT_FILE,
            {
                "updated_at": time.time(),
                "status": status,
                "include_exit": True,
                **payload,
            },
        )

    def _run_simulation(self) -> str:
        self._write_result("running")
        count = len(CRUISE_ROOMS) + 1
        route = list(CRUISE_ROOMS)
        route.append(("exit", "比赛出口"))
        for index, (_, name) in enumerate(route, 1):
            if self.stop_event.is_set():
                self._write_result("stopped", room=name, index=index, count=count)
                return "stopped"
            update_sim_state(
                cruise_room=name,
                cruise_index=index,
                cruise_count=count,
            )
            event = {
                "event": "room_arrived",
                "room": name,
                "index": index,
                "count": count,
            }
            self.progress.emit(event)
            self.log.emit(f"[巡航仿真] 已到达 {name}（{index}/{count}）。")
            time.sleep(0.6)
        self._write_result(
            "completed",
            room="比赛出口" if self.include_exit else "餐厅",
        )
        return "completed"

    def run(self) -> None:
        if SIMULATION:
            result = self._run_simulation()
            self.finished_with.emit(result)
            return

        exit_arg = "--include-exit" if self.include_exit else "--no-include-exit"
        if self.resume:
            exit_arg += " --resume"
        remote = (
            "source /opt/ros/humble/setup.bash; "
            'source "$HOME/wheeltec_ros2/install/setup.bash"; '
            "export ROS_DOMAIN_ID=186 ROS_LOCALHOST_ONLY=1; "
            'exec python3 -u "$HOME/.local/share/r550_dec09/field/r550_cruise_task.py" '
            f"{exit_arg} --execute --observe-seconds 1.5 --per-leg-timeout 180 "
            "--result-file /tmp/r550_cruise_progress.json"
        )
        self._write_result("running")
        try:
            self.proc = subprocess.Popen(
                ssh_command(remote),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            assert self.proc.stdout is not None
            final_status = "failed"
            index = 1
            count = len(CRUISE_ROOMS) + 1
            for raw in self.proc.stdout:
                if self.stop_event.is_set():
                    self.stop()
                    break
                line = raw.rstrip()
                if not line:
                    continue
                if line.startswith("R550_CRUISE_EVENT "):
                    try:
                        event = json.loads(line[len("R550_CRUISE_EVENT ") :])
                    except json.JSONDecodeError:
                        self.log.emit(f"[巡航] {line}")
                        continue
                    kind = str(event.get("event", ""))
                    if kind == "route_planned":
                        route = event.get("route", [])
                        count = len(route) if isinstance(route, list) else count
                        names = [
                            str(item.get("name", ""))
                            for item in route
                            if isinstance(item, dict)
                        ]
                        self.log.emit("[巡航] 路线：" + " → ".join(names))
                    elif kind == "mission_progress":
                        try:
                            index = int(event.get("index", index))
                            count = int(event.get("total", count))
                        except (TypeError, ValueError):
                            pass
                    elif kind == "leg_started":
                        self.log.emit(
                            f"[巡航] 前往 {event.get('name', event.get('room'))}"
                            f"（{index}/{count}）。"
                        )
                        self.progress.emit(
                            {
                                "event": "room_started",
                                "name": event.get("name"),
                                "index": index,
                                "count": count,
                            }
                        )
                    elif kind == "leg_arrived":
                        self.log.emit(
                            f"[巡航] 到达 {event.get('name', event.get('room'))}"
                            f"（{index}/{count}），终点误差 "
                            f"{event.get('position_error_m', '?')} m。"
                        )
                        self.progress.emit(
                            {
                                "event": "room_arrived",
                                "name": event.get("name"),
                                "index": index,
                                "count": count,
                            }
                        )
                    elif kind == "room_deferred":
                        self.log.emit("[巡航] " + event["message"])
                    elif kind == "mission_completed":
                        final_status = "completed"
                        self.log.emit(f"[巡航] {event.get('detail', '任务完成。')}")
                    elif kind in ("mission_stopped",):
                        final_status = "stopped"
                    elif kind in ("mission_failed", "mission_error", "leg_failed"):
                        final_status = "failed"
                        self.log.emit(
                            f"[巡航] 失败：{event.get('message', event.get('reason', 'unknown'))}"
                        )
                    elif kind == "observing":
                        self.log.emit(
                            f"[巡航] 在 {event.get('name')} 观察 "
                            f"{event.get('seconds')} 秒。"
                        )
                    else:
                        self.log.emit(f"[巡航] {event}")
                else:
                    self.log.emit(f"[巡航] {line}")
            code = self.proc.wait()
            self.proc = None
            if self.stop_event.is_set():
                final_status = "stopped"
            elif code != 0 and final_status != "completed":
                final_status = "failed"
                self.log.emit(f"[巡航] 车端进程退出码 {code}。")
            self._write_result(final_status, return_code=code)
            self.finished_with.emit(final_status)
        except (OSError, subprocess.SubprocessError) as exc:
            self._write_result("failed", reason=str(exc))
            self.log.emit(f"[巡航] 启动失败：{exc}")
            self.finished_with.emit("failed")
        finally:
            self.proc = None


class NavigationTask(QThread):
    """Single-goal navigation for the shared natural-language input."""

    log = pyqtSignal(str)
    finished_with = pyqtSignal(str)

    def __init__(self, command: MissionCommand) -> None:
        super().__init__()
        self.command = command
        self.stop_event = threading.Event()
        self.proc: subprocess.Popen[str] | None = None

    def stop(self) -> None:
        self.stop_event.set()
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass

    def run(self) -> None:
        assert self.command.x is not None and self.command.y is not None
        yaw = float(self.command.yaw or 0.0)
        if SIMULATION:
            update_sim_state(
                navigation_target=self.command.to_dict()
                if hasattr(self.command, "to_dict")
                else self.command.label
            )
            time.sleep(0.8)
            self.log.emit(f"[导航仿真] 已到达 {self.command.label}。")
            self.finished_with.emit("completed")
            return
        remote = (
            "source /opt/ros/humble/setup.bash; "
            'source "$HOME/wheeltec_ros2/install/setup.bash"; '
            "export ROS_DOMAIN_ID=186 ROS_LOCALHOST_ONLY=1; "
            'exec python3 -u "$HOME/robocup_nav/scripts/r550_nav_to_pose.py" '
            f"--x {self.command.x:.6f} --y {self.command.y:.6f} "
            f"--yaw {yaw:.3f} --nav-timeout 180 --execute"
        )
        try:
            self.proc = subprocess.Popen(
                ssh_command(remote),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            assert self.proc.stdout is not None
            lines: list[str] = []
            for raw in self.proc.stdout:
                if self.stop_event.is_set():
                    self.stop()
                    break
                line = raw.rstrip()
                if line:
                    lines.append(line)
                    self.log.emit(f"[导航] {line}")
            code = self.proc.wait()
            self.proc = None
            success = code == 0 and any("导航成功" in line for line in lines)
            self.finished_with.emit(
                "completed" if success else "stopped" if self.stop_event.is_set() else "failed"
            )
        except (OSError, subprocess.SubprocessError) as exc:
            self.log.emit(f"[导航] 启动失败：{exc}")
            self.finished_with.emit("failed")
        finally:
            self.proc = None


class SearchTask(QThread):
    log = pyqtSignal(str)
    result = pyqtSignal(str, str, float)
    finished_with = pyqtSignal(str)

    def __init__(self, command: MissionCommand, camera: CameraYolo) -> None:
        super().__init__()
        self.command = command
        self.camera = camera
        self.stop_event = threading.Event()
        self.proc: subprocess.Popen[str] | None = None
        self.reported = False
        self.view_since = math.inf
        self.survey = command.object_cn == "全部物品" and not command.object_en
        self.inventory = {}
        self.attempt = 1

    def stop(self) -> None:
        self.stop_event.set()

    def monitor_survey(self, proc, events):
        # H = heartbeat, P = pause, R = resume only after the car confirmed idle.
        def send(byte):
            proc.stdin.write(byte)
            proc.stdin.flush()

        def announce(label):
            path, sentence = recognition_audio(label, self.command.room)
            play_search_usb(path)
            return sentence

        pool = ThreadPoolExecutor(max_workers=1)
        state = "starting"
        heartbeat = 0.
        playing = None
        deadline = time.monotonic() + 720.
        try:
            while proc.poll() is None and not self.stop_event.is_set():
                now = time.monotonic()
                if now > deadline:
                    raise RuntimeError("两圈环视总等待超时。")
                while not events.empty():
                    event = events.get()
                    if event == "SURVEY_SUCCESS":
                        return
                    if state == "starting":
                        with self.camera.lock:
                            self.camera.survey_hits.clear()
                            self.camera.survey_since = now
                    state = "final" if event == "SURVEY_FINAL" else "stopped"
                    settle_until = now + .65
                with self.camera.lock:
                    hits = dict(self.camera.survey_hits)
                    last = self.camera.last_inference
                if now - last > 1.8:
                    raise RuntimeError("YOLO 无新鲜画面，停止环视。")
                if now >= heartbeat and state != "ending":
                    send("H")
                    heartbeat = now + .3
                if playing is not None and playing.done():
                    sentence = playing.result()
                    self.inventory[current] = hits[current]
                    self.log.emit(f"[全物品寻物] 已播报 {sentence} {hits[current]:.1%}")
                    playing = None
                unseen = [key for key in hits if key not in self.inventory]
                if state == "moving" and unseen:
                    send("P")
                    state = "pausing"
                elif state in ("stopped", "final") and playing is None:
                    if unseen:
                        current = max(unseen, key=hits.get)
                        playing = pool.submit(announce, current)
                    elif now >= settle_until and last >= settle_until - .65:
                        send("R")
                        state = "ending" if state == "final" else "moving"
                self.stop_event.wait(.04)
        finally:
            with self.camera.lock:
                self.camera.survey_since = math.inf
                self.camera.survey_hits.clear()
            pool.shutdown(wait=False, cancel_futures=True)

    def _remote_step(self, *, scan: bool) -> int:
        if self.command.room not in ROOMS or self.stop_event.is_set():
            raise RuntimeError("房间无效或任务已停止。")
        survey = scan and self.survey
        remote = (
            "source /opt/ros/humble/setup.bash && "
            'source "$HOME/wheeltec_ros2/install/setup.bash" && '
            "export ROS_DOMAIN_ID=186 ROS_LOCALHOST_ONLY=1 && "
            'exec python3 -u "$HOME/.local/share/r550_dec09/field/r550_search_nav.py" '
            f"--room {self.command.room} --attempt {self.attempt} --execute"
            + (" --here" if HERE.search(self.command.raw) and not scan else "")
            + (" --survey" if survey else " --scan" if scan else "")
        )
        proc = self.proc = subprocess.Popen(
            ssh_command(remote), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True,
        )
        lines = []
        events = SimpleQueue()
        def receive():
            for raw in proc.stdout:
                line = raw.strip()
                lines.append(line)
                if line in ("SURVEY_STOPPED", "SURVEY_FINAL", "SURVEY_SUCCESS"):
                    events.put(line)
                self.log.emit("[寻物导航] " + line)
        reader = threading.Thread(target=receive, daemon=True)
        reader.start()
        requested = False
        try:
            if survey:
                self.monitor_survey(proc, events)
                if self.stop_event.is_set():
                    proc.stdin.close()
                proc.wait(timeout=10)
            while not survey and proc.poll() is None:
                if self.stop_event.is_set() or (scan and self._announce()):
                    requested = True
                    proc.stdin.close()  # SSH EOF prompts the car to cancel and await terminal status.
                    proc.wait(timeout=10)
                    break
                time.sleep(0.05)
            reader.join(timeout=2)
        finally:
            if not proc.stdin.closed:
                proc.stdin.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.terminate()
            self.proc = None
        if self.stop_event.is_set():
            return 130
        if scan and requested and proc.returncode == 130 and "SEARCH_CANCELED" in lines:
            return 0
        if not scan and proc.returncode == 4 and any(s.startswith("SEARCH_RETRYABLE ") for s in lines):
            return 4
        marker = "SURVEY_SUCCESS" if survey else "SPIN_SCAN_SUCCESS" if scan else "SEARCH_ARRIVED"
        if proc.returncode != 0 or marker not in lines:
            raise RuntimeError(f"车端动作未确认成功，停止后续运动（退出码 {proc.returncode}）。")
        return 0

    def _run_navigation(self, x: float, y: float, yaw: float) -> bool:
        if SIMULATION:
            if HERE.search(self.command.raw):
                update_sim_state(visible_target=self.command.object_en)
                return True
            update_sim_state(visible_target="")
            angular = 0.0 if abs(yaw) < 1.0 else 0.55
            linear = 0.16 if angular == 0.0 else 0.0
            command = [
                str(HOME / "robocup_yolo/.venv/bin/python"),
                "-u",
                str(HOME / ".local/share/r550_workbench/r550_workbench_sim_drive.py"),
                "--linear",
                str(linear),
                "--angular",
                str(angular),
                "--seconds",
                "1.2",
            ]
            self.log.emit(
                f"[仿真导航] x={x:.2f}, y={y:.2f}, yaw={yaw:.1f}°, "
                f"linear={linear:.2f}, angular={angular:.2f}"
            )
            proc = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            for line in (proc.stdout + proc.stderr).splitlines():
                if line.strip():
                    self.log.emit(f"[Gazebo] {line.strip()}")
            if proc.returncode != 0:
                return False
            update_sim_state(last_search_motion=proc.stdout.strip())
            update_sim_state(visible_target=self.command.object_en)
            time.sleep(0.8)
            return True
        return self._remote_step(scan=False) == 0

    def _dwell_for_target(self, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while not self.stop_event.is_set() and time.monotonic() < deadline:
            if self._announce():
                return True
            self.stop_event.wait(0.05)
        return False

    def _announce(self) -> bool:
        if self.stop_event.is_set():
            return False
        if self.reported:
            return True
        score = self.camera.search_score(self.command.object_en, self.view_since)
        if score is None:
            return False
        self.reported = True
        self.result.emit(self.command.room, self.command.object_cn, score)
        return True

    def search(self) -> str:
        room = self.command.room
        coords = load_room_coordinates()[room]
        self.camera.set_target(self.command.object_en)
        self.log.emit(f"开始寻物：{room} / {self.command.object_cn}。" +
                      ("到达后环视两圈，停稳播报。" if self.survey else "到达后首帧命中即播报。"))
        if self.survey and SIMULATION:
            raise RuntimeError("仿真相机不支持双圈实景环视。")
        if not self.camera.camera_frames.wait(timeout=18):
            return "camera_timeout"
        for self.attempt in range(1, 6):
            if self.stop_event.is_set():
                return "stopped"
            self.log.emit("确认当前寻物点。" if HERE.search(self.command.raw)
                          else f"导航到房间中心，尝试 {self.attempt}/5。")
            if self._run_navigation(coords["x"], coords["y"], coords["yaw"]):
                break
            if self.stop_event.is_set():
                return "stopped"
            if self.attempt < 5:
                self.stop_event.wait(1.)
        else:
            return "navigation_failed"
        # Only frames received after confirmed arrival belong to this room.
        self.view_since = time.monotonic()
        if self.survey:
            self._remote_step(scan=True)
            return "stopped" if self.stop_event.is_set() else "survey_complete"
        if self._dwell_for_target(2.5):
            return "found"
        if self.stop_event.is_set():
            return "stopped"
        self.log.emit("到达后未发现目标，开始 360° 环视。")
        if not SIMULATION:
            self._remote_step(scan=True)
        if self.reported or self._dwell_for_target(4.):
            return "found"
        return "stopped" if self.stop_event.is_set() else "not_found"

    def run(self) -> None:
        try:
            result = self.search()
        except Exception as exc:
            self.log.emit(f"[寻物] {exc}")
            result = "navigation_error"
        self.finished_with.emit("stopped" if self.stop_event.is_set() else result)


class StatusBadge(QWidget):
    clicked = pyqtSignal()

    def __init__(
        self,
        title: str,
        initial: str = "未启动",
        action_tooltip: str = "",
    ) -> None:
        super().__init__()
        self.action_tooltip = action_tooltip
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        self.dot = QLabel("●")
        self.dot.setFixedWidth(18)
        self.dot.setAlignment(Qt.AlignCenter)
        self.title = QLabel(title)
        self.title.setMinimumWidth(82)
        self.value = QLabel(initial)
        self.value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.value.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        layout.addWidget(self.dot)
        layout.addWidget(self.title)
        layout.addWidget(self.value)
        self.title.setObjectName("statusTitle")
        self.value.setObjectName("statusValue")
        self.set_state(STATE_OFF, initial)
        self.setFixedHeight(32)
        if action_tooltip:
            self.setCursor(Qt.PointingHandCursor)
            self.setToolTip(action_tooltip)

    def set_state(self, state: str, text: str) -> None:
        color = COLORS.get(state, COLORS[STATE_OFF])
        self.dot.setStyleSheet(f"color: {color}; font-size: 16px;")
        self.value.setText(text)

    def mouseReleaseEvent(self, event: Any) -> None:
        if self.action_tooltip and event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class MainWindow(QMainWindow):
    live_voice_done = pyqtSignal(str)

    def __init__(self, initial_command: str = "") -> None:
        global REMOTE_MANAGER
        super().__init__()
        if not SIMULATION and REMOTE_MANAGER is None:
            try:
                REMOTE_MANAGER = RemoteLinkManager()
            except Exception:
                REMOTE_MANAGER = None
        self.setWindowTitle("R550 智能寻物工作台")
        self.resize(1480, 900)
        self.setMinimumSize(QSize(1180, 760))
        self.latest_pixmap: QPixmap | None = None
        self.yolo_log = YoloLogWindow()
        self.live_voice = LiveAnnouncements()
        self.live_busy = False
        self.live_voice_done.connect(self.finish_live_voice)
        self.field_phase = "off"
        self.field_runner: FieldRunner | None = None
        self.camera: CameraYolo | None = None
        self.search_task: SearchTask | None = None
        self.cruise_task: CruiseTask | None = None
        self.navigation_task: NavigationTask | None = None
        self.vision_stop_worker: VisionStopWorker | None = None
        self.remote_worker: RemoteLinkWorker | None = None
        self.remote_active = False
        self.rviz_proc: subprocess.Popen[bytes] | None = None
        self.vision_cleanup_done = True
        self.stop_requested = False
        self.latest_status: dict[str, Any] = {}
        self.latest_snapshot: Any = None
        self.last_search_result: dict[str, Any] | None = None
        self.search_queue = []
        self.last_search_room = ""
        self.running_search_text = ""
        self.status_sequence = 0
        self.status_cache = StatusCache(max_age_s=6.0)
        self.control: ControlGates | None = None
        self.status_stale = False
        self.offline_polls = 0
        self.last_camera_frame_monotonic = 0.0
        self.last_yolo_frame_monotonic = 0.0
        self.vision_restart_attempt = 0
        self.vision_restart_timer = QTimer(self)
        self.vision_restart_timer.setSingleShot(True)
        self.vision_restart_timer.timeout.connect(self.restart_vision_after_failure)
        try:
            stale_command = json.loads(CONTROL_COMMAND_FILE.read_text(encoding="utf-8"))
            self.last_control_id = str(stale_command.get("id", ""))
        except (OSError, ValueError, TypeError):
            self.last_control_id = ""
        self.camera_state = STATE_OFF
        self.command_ready = False

        self.poll = StatusPoller()
        self.poll.status.connect(self.on_remote_status)
        self.poll.start()
        self.status_freshness_timer = QTimer(self)
        self.status_freshness_timer.timeout.connect(self.check_status_freshness)
        self.status_freshness_timer.start(1000)
        self.control_timer = QTimer(self)
        self.control_timer.timeout.connect(self.poll_control_command)
        self.control_timer.start(400)
        self.build_ui()
        self.refresh_voice_status()
        self.log("工作台已启动，正在连接小车。")
        if initial_command:
            self.stage_command(initial_command)

    def build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(20, 18, 20, 18)
        outer.setSpacing(14)

        header = QFrame()
        header.setObjectName("header")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 14, 20, 14)
        title_box = QVBoxLayout()
        title = QLabel("R550 智能寻物工作台")
        title.setObjectName("appTitle")
        subtitle = QLabel("连接 · 状态 · 视觉 · 导航 · 寻物 · 四房间巡航")
        subtitle.setObjectName("subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header_layout.addLayout(title_box)
        header_layout.addStretch(1)
        self.connection_badge = StatusBadge("小车连接", "连接中")
        self.connection_badge.setMinimumWidth(230)
        self.connection_badge.set_state(STATE_WARN, "连接中")
        reconnect = QPushButton("重新连接")
        reconnect.setObjectName("secondary")
        reconnect.clicked.connect(self.reconnect)
        header_layout.addWidget(self.connection_badge)
        header_layout.addWidget(reconnect)
        outer.addWidget(header)

        content = QHBoxLayout()
        content.setSpacing(14)
        outer.addLayout(content, 1)

        left = QFrame()
        left.setObjectName("panel")
        left.setFixedWidth(292)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(18, 18, 18, 18)
        left_layout.setSpacing(10)
        section = QLabel("系统状态")
        section.setObjectName("sectionTitle")
        left_layout.addWidget(section)
        self.badges: dict[str, StatusBadge] = {}
        for key, label, tooltip in (
            ("camera", "相机", ""),
            ("yolo", "YOLO", "点击启动相机和 YOLO"),
            ("base", "底盘", ""),
            ("lidar", "雷达", ""),
            ("localization", "定位/地图", ""),
            ("nav2", "Nav2", "点击启动导航、定位和 RViz"),
            ("collision", "避障监控", ""),
            ("voice", "语音播报", ""),
            ("remote", "远程链路", ""),
        ):
            badge = StatusBadge(label, action_tooltip=tooltip)
            self.badges[key] = badge
            left_layout.addWidget(badge)
        self.badges["yolo"].clicked.connect(self.start_vision)
        self.badges["nav2"].clicked.connect(self.start_navigation_stack)
        click_hint = QLabel("YOLO 和 Nav2 状态行可直接点击启动")
        click_hint.setObjectName("muted")
        click_hint.setWordWrap(True)
        left_layout.addWidget(click_hint)
        self.remote_button = QPushButton("启用远程增强")
        self.remote_button.setObjectName("secondary")
        self.remote_button.clicked.connect(self.enable_remote_link)
        self.remote_button.setEnabled(not SIMULATION and REMOTE_MANAGER is not None)
        self.remote_button.setVisible(False)
        left_layout.addWidget(self.remote_button)
        self.set_badge(
            "remote",
            STATE_OFF,
            "仿真相连" if SIMULATION else "未启用",
        )
        left_layout.addSpacing(8)
        phase_label = QLabel("导航阶段")
        phase_label.setObjectName("sectionTitleSmall")
        left_layout.addWidget(phase_label)
        self.phase_value = QLabel("未启动")
        self.phase_value.setObjectName("phaseValue")
        self.phase_value.setWordWrap(True)
        left_layout.addWidget(self.phase_value)
        left_layout.addStretch(1)
        self.start_nav_button = QPushButton("启动导航栈")
        self.start_nav_button.setObjectName("primary")
        self.start_nav_button.clicked.connect(self.start_navigation_stack)
        left_layout.addWidget(self.start_nav_button)
        self.p1_pose_button = QPushButton("P1 一键定位")
        self.p1_pose_button.setObjectName("secondary")
        self.p1_pose_button.clicked.connect(lambda: self.send_field("POSE_P1"))
        left_layout.addWidget(self.p1_pose_button)
        self.ready_button = QPushButton("定位完成  READY")
        self.ready_button.setObjectName("secondary")
        self.ready_button.clicked.connect(lambda: self.send_field("READY"))
        left_layout.addWidget(self.ready_button)
        self.auto_short_button = QPushButton("自动 0.5 m 短测")
        self.auto_short_button.setObjectName("secondary")
        self.auto_short_button.clicked.connect(lambda: self.send_field("SHORT"))
        left_layout.addWidget(self.auto_short_button)
        self.go_button = QPushButton("短测确认  GO")
        self.go_button.setObjectName("warning")
        self.go_button.clicked.connect(lambda: self.send_field("GO"))
        left_layout.addWidget(self.go_button)
        self.exit_button = QPushButton("返回出口  EXIT")
        self.exit_button.setObjectName("warning")
        self.exit_button.clicked.connect(lambda: self.send_field("EXIT"))
        left_layout.addWidget(self.exit_button)
        self.auto_exit_button = QPushButton("自动选择出口 P9")
        self.auto_exit_button.clicked.connect(lambda: self.send_field("EXIT_AUTO"))
        left_layout.addWidget(self.auto_exit_button)
        self.cruise_button = QPushButton("四房间巡航（含出口）")
        self.cruise_button.setObjectName("secondary")
        self.cruise_button.clicked.connect(self.start_cruise_clicked)
        cruise_row = QHBoxLayout()
        cruise_row.addWidget(self.cruise_button)
        self.resume_button = QPushButton("继续上次巡航")
        self.resume_button.setObjectName("secondary")
        self.resume_button.setVisible(not SIMULATION)
        self.resume_button.clicked.connect(lambda: self.start_cruise(include_exit=True, resume=True))
        cruise_row.addWidget(self.resume_button)
        left_layout.addLayout(cruise_row)
        self.rviz_button = QPushButton("重开 RViz")
        self.rviz_button.setObjectName("secondary")
        self.rviz_button.clicked.connect(self.restart_rviz)
        left_layout.addWidget(self.rviz_button)
        content.addWidget(left)

        center = QFrame()
        center.setObjectName("panel")
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(14, 14, 14, 14)
        center_layout.setSpacing(10)
        camera_header = QHBoxLayout()
        camera_title = QLabel("小车摄像头 / YOLO 实时画面")
        camera_title.setObjectName("sectionTitle")
        self.camera_fps = QLabel("等待视频")
        self.camera_fps.setObjectName("muted")
        camera_header.addWidget(camera_title)
        camera_header.addStretch(1)
        camera_header.addWidget(self.camera_fps)
        center_layout.addLayout(camera_header)
        self.video = QLabel("连接小车后点击“启动视觉 / YOLO”")
        self.video.setObjectName("video")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setMinimumSize(640, 480)
        self.video.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        center_layout.addWidget(self.video, 1)
        quick = QHBoxLayout()
        self.start_vision_button = QPushButton("启动视觉 / YOLO")
        self.start_vision_button.setObjectName("primary")
        self.start_vision_button.clicked.connect(self.start_vision)
        self.stop_task_button = QPushButton("停止当前任务")
        self.stop_task_button.setObjectName("danger")
        self.stop_task_button.clicked.connect(self.stop_current_task)
        self.stop_all_button = QPushButton("全部停止")
        self.stop_all_button.setObjectName("danger")
        self.stop_all_button.clicked.connect(self.stop_all)
        quick.addWidget(self.start_vision_button)
        quick.addWidget(self.stop_task_button)
        quick.addStretch(1)
        quick.addWidget(self.stop_all_button)
        center_layout.addLayout(quick)
        content.addWidget(center, 1)

        right = QFrame()
        right.setObjectName("panel")
        right.setFixedWidth(352)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(18, 18, 18, 18)
        right_layout.setSpacing(11)
        command_title = QLabel("自然语言任务")
        command_title.setObjectName("sectionTitle")
        right_layout.addWidget(command_title)
        hint = QLabel(
            "例如“去客厅找苹果，再去书房找书”。每站结束后点击继续，"
            "也可改为“在这里找鼠标”或输入新的房间和物品。"
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        right_layout.addWidget(hint)
        self.command_input = QLineEdit()
        self.command_input.setObjectName("commandInput")
        self.command_input.setPlaceholderText("我要去客厅寻找 / 去书房找书 / 四房间巡航")
        self.command_input.returnPressed.connect(self.execute_command)
        right_layout.addWidget(self.command_input)
        self.parsed = QLabel("等待指令")
        self.parsed.setObjectName("parsed")
        self.parsed.setWordWrap(True)
        right_layout.addWidget(self.parsed)
        self.execute_button = QPushButton("执行当前任务")
        self.execute_button.setObjectName("primary")
        self.execute_button.clicked.connect(self.execute_command)
        self.execute_button.setEnabled(False)
        right_layout.addWidget(self.execute_button)
        self.next_search_button = QPushButton("从当前位置继续寻物")
        self.next_search_button.setObjectName("secondary")
        self.next_search_button.setEnabled(False)
        self.next_search_button.clicked.connect(self.continue_search)
        right_layout.addWidget(self.next_search_button)
        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setObjectName("separator")
        right_layout.addWidget(separator)
        support_title = QLabel("可识别指令")
        support_title.setObjectName("sectionTitleSmall")
        right_layout.addWidget(support_title)
        support = QLabel(
            "任务：寻物、四房间巡航（可加“返回出口”）\n"
            "房间：客厅、卧室、书房、餐厅\n"
            "物品：苹果、书、橙子、杯子、香蕉、键盘、剪刀、鼠标、瓶子、手机、遥控器、椅子、桌子、电视、人"
        )
        support.setObjectName("muted")
        support.setWordWrap(True)
        right_layout.addWidget(support)
        right_layout.addStretch(1)
        safety = QLabel(
            "安全约束\n"
            "• 必须先完成 RViz 定位和 0.5 m 短测\n"
            "• 寻物命令不会跳过 Nav2 避障链路\n"
            "• 急停以车体实体急停为准"
        )
        safety.setObjectName("safety")
        safety.setWordWrap(True)
        right_layout.addWidget(safety)
        content.addWidget(right)

        self.log_box = QPlainTextEdit()
        self.log_box.setObjectName("log")
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(1200)
        self.log_box.setFixedHeight(170)
        outer.addWidget(self.log_box)
        self.setStyleSheet(self.style_sheet())
        self.update_control_states()

    @staticmethod
    def style_sheet() -> str:
        return """
        * {
            font-family: "Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans";
            color: #e8edf4;
            font-size: 13px;
        }
        #root { background: #0b111a; }
        #header, #panel {
            background: #121b27;
            border: 1px solid #223145;
            border-radius: 12px;
        }
        #header { background: #101925; }
        #appTitle { font-size: 22px; font-weight: 600; color: #f4f7fb; }
        #subtitle { color: #7f91a8; font-size: 12px; }
        #sectionTitle { font-size: 15px; font-weight: 600; color: #f1f5fa; }
        #sectionTitleSmall { font-size: 13px; font-weight: 600; color: #b8c5d6; }
        #statusTitle { color: #aab7c8; }
        #statusValue { color: #eef3f9; font-size: 12px; }
        #phaseValue {
            color: #f0bd4e;
            background: #0c1420;
            border: 1px solid #243247;
            border-radius: 8px;
            padding: 10px;
        }
        #video {
            background: #070b11;
            border: 1px solid #26364b;
            border-radius: 10px;
            color: #74849a;
            font-size: 14px;
        }
        #muted { color: #8292a7; }
        #parsed {
            color: #a9d7ff;
            background: #0c1724;
            border-left: 3px solid #4fa8ff;
            padding: 9px;
            border-radius: 5px;
        }
        #safety {
            color: #e7c878;
            background: #211c0f;
            border: 1px solid #4c3e1b;
            border-radius: 8px;
            padding: 11px;
            line-height: 1.55;
        }
        QLineEdit#commandInput {
            background: #0a121d;
            border: 1px solid #2b3d54;
            border-radius: 8px;
            padding: 10px;
            selection-background-color: #2468a6;
        }
        QLineEdit#commandInput:focus { border: 1px solid #4fa8ff; }
        QPlainTextEdit#log {
            background: #080e16;
            border: 1px solid #223145;
            border-radius: 10px;
            color: #a8b7c9;
            font-family: "JetBrains Mono", "DejaVu Sans Mono";
            font-size: 12px;
            padding: 8px;
        }
        QPushButton {
            min-height: 34px;
            border-radius: 7px;
            padding: 0 13px;
            border: 1px solid #2c3d52;
            background: #182333;
            color: #dfe7f0;
        }
        QPushButton:hover { background: #213047; }
        QPushButton:pressed { background: #142030; }
        QPushButton:disabled { color: #596779; background: #101823; border-color: #1c2837; }
        QPushButton#primary {
            background: #247dcc;
            border-color: #3295ee;
            color: #ffffff;
            font-weight: 600;
        }
        QPushButton#primary:hover { background: #2b8ce1; }
        QPushButton#warning {
            background: #7a5b16;
            border-color: #b18a2b;
            color: #fff3c6;
            font-weight: 600;
        }
        QPushButton#danger {
            background: #47222a;
            border-color: #803b49;
            color: #ffd9df;
        }
        QPushButton#secondary { background: #172538; }
        QPushButton#primary:disabled,
        QPushButton#warning:disabled,
        QPushButton#danger:disabled,
        QPushButton#secondary:disabled {
            color: #596779;
            background: #101823;
            border-color: #1c2837;
        }
        #separator { color: #243348; }
        """

    def log(self, text: str) -> None:
        for raw in str(text).splitlines():
            line = f"[{timestamp()}] {raw}"
            self.log_box.appendPlainText(line)
            try:
                with UI_LOG_FILE.open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
            except OSError:
                pass
        bar = self.log_box.verticalScrollBar()
        bar.setValue(bar.maximum())

    def set_badge(self, key: str, state: str, text: str) -> None:
        badge = self.badges.get(key)
        if badge is not None:
            badge.set_state(state, text)

    def refresh_voice_status(self) -> None:
        try:
            items = [voice_cache.arrival(room) for room in voice_cache.ROOMS]
            items += [
                voice_cache.detection(room, label)
                for room in voice_cache.ROOMS
                for label in voice_cache.OBJECTS
            ]
            missing = [
                text
                for text in items
                if not (
                    voice_cache.voice._cache_path(text).is_file()
                    and voice_cache.voice._cache_path(text).stat().st_size > 0
                )
            ]
            local_items = [
                search_audio_path(room, object_cn)
                for room in ("客厅", "卧室", "书房", "餐厅")
                for object_cn in OBJECTS
            ]
            local_missing = [
                path for path in local_items if not path.is_file() or path.stat().st_size <= 0
            ]
            if missing or local_missing:
                self.set_badge(
                    "voice",
                    STATE_WARN,
                    f"缺 {len(missing) + len(local_missing)} 条",
                )
            else:
                self.set_badge("voice", STATE_GOOD, f"寻物 {len(local_items)} 条就绪")
        except Exception as exc:
            self.set_badge("voice", STATE_WARN, "检查异常")
            self.log(f"语音缓存检查失败：{exc}")

    def reconnect(self) -> None:
        self.connection_badge.set_state(STATE_WARN, "连接中")
        self.poll.request_refresh()
        self.log("正在重新检查小车连接。")

    def enable_remote_link(self) -> None:
        if SIMULATION or REMOTE_MANAGER is None:
            self.log("仿真模式不使用远程网络增强。")
            return
        if self.remote_worker is not None and self.remote_worker.isRunning():
            return
        action = "stop" if self.remote_active else "start"
        self.remote_button.setEnabled(False)
        self.remote_button.setText("正在检查远程链路…")
        self.remote_worker = RemoteLinkWorker(REMOTE_MANAGER, action)
        self.remote_worker.result.connect(self.on_remote_link_result)
        self.remote_worker.finished.connect(self.on_remote_worker_finished)
        self.remote_worker.start()

    def on_remote_link_result(self, result: dict[str, Any]) -> None:
        self.remote_active = bool(result.get("remote_active"))
        provider = str(result.get("effective_provider") or result.get("provider") or "direct")
        latency = result.get("latency_ms")
        message = str(result.get("message") or "")
        if self.remote_active:
            suffix = f" {latency:.0f} ms" if isinstance(latency, (int, float)) else ""
            self.set_badge("remote", STATE_GOOD, f"{provider}{suffix}")
            self.remote_button.setText("恢复同热点直连")
            self.log(f"远程链路已启用：{provider}。{message}")
        elif result.get("fallback_active") and result.get("remote_requested"):
            self.set_badge("remote", STATE_WARN, "已回退直连")
            self.remote_button.setText("重试远程增强")
            self.log(f"远程增强未启用，保持同热点直连。{message}")
        else:
            self.set_badge("remote", STATE_GOOD, "同热点直连")
            self.remote_button.setText("启用远程增强")
            if message:
                self.log(message)
        self.poll.request_refresh()

    def on_remote_worker_finished(self) -> None:
        self.remote_worker = None
        self.remote_button.setEnabled(not SIMULATION and REMOTE_MANAGER is not None)

    def on_remote_status(self, data: dict[str, Any]) -> None:
        if not data.get("connected"):
            self.offline_polls += 1
            if (
                self.offline_polls < 2
                and self.latest_snapshot is not None
                and self.latest_snapshot.connected
            ):
                self.connection_badge.set_state(STATE_WARN, "连接抖动，保持上次状态")
                return
        else:
            self.offline_polls = 0
        self.latest_status = data
        self.status_stale = False
        camera_running = self.camera is not None and self.camera.isRunning()
        local = {
            "camera_frame_monotonic": self.last_camera_frame_monotonic or None,
            "camera_frame_valid": self.last_camera_frame_monotonic > 0,
            "yolo_process": camera_running,
            "yolo_frame_monotonic": self.last_yolo_frame_monotonic or None,
            "yolo_frame_valid": self.last_yolo_frame_monotonic > 0,
        }
        self.status_sequence += 1
        if SIMULATION:
            simulation_data = dict(data)
            simulation_data["field_phase"] = self.field_phase
            snapshot = snapshot_from_simulation_state(
                simulation_data,
                sequence=self.status_sequence,
                local=local,
            )
        else:
            snapshot = snapshot_from_legacy_status(
                data,
                sequence=self.status_sequence,
                field_phase=self.field_phase,
                local=local,
            )
        if not self.status_cache.update(snapshot):
            return
        self.latest_snapshot = snapshot
        self.control = control_gates(snapshot)
        connection = snapshot.components["connection"]
        if snapshot.connected:
            self.connection_badge.set_state(
                connection.state,
                f"已连接 {data.get('host', '')}".strip(),
            )
        else:
            self.connection_badge.set_state(STATE_WARN, "连接异常")
        for key in ("camera", "yolo", "base", "lidar", "localization", "nav2", "collision"):
            component = snapshot.components[key]
            self.set_badge(key, component.state, component.text)
        self.update_control_states()

    def check_status_freshness(self) -> None:
        view = self.status_cache.read()
        if not view.stale or self.latest_snapshot is None or self.status_stale:
            return
        self.status_stale = True
        stale_data = dict(self.latest_status)
        stale_data["connected"] = False
        stale_data["error"] = "状态快照已过期"
        self.log("状态快照超过 6 秒未更新，所有实时状态已降级。")
        self.on_remote_status(stale_data)
        self.status_stale = True

    def poll_control_command(self) -> None:
        try:
            command = json.loads(CONTROL_COMMAND_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return
        command_id = str(command.get("id", ""))
        if not command_id or command_id == self.last_control_id:
            return
        self.last_control_id = command_id
        action = str(command.get("action", "")).strip().lower()
        text = str(command.get("text", "")).strip()
        result: dict[str, Any] = {
            "id": command_id,
            "action": action,
            "ok": False,
            "phase": self.field_phase,
        }
        if action in ("initial_pose", "ready", "short", "go", "exit", "exit_auto"):
            mapping = {
                "initial_pose": "POSE_P1",
                "ready": "READY",
                "short": "SHORT",
                "go": "GO",
                "exit": "EXIT",
                "exit_auto": "EXIT_AUTO",
            }
            gates = self.control
            allowed = {
                "initial_pose": self.field_phase == "awaiting_ready",
                "ready": bool(gates and gates.ready_enabled),
                "short": self.field_phase == "awaiting_short_goal",
                "go": bool(gates and gates.go_enabled),
                "exit": self.field_phase == "return_confirm",
                "exit_auto": self.field_phase == "ready",
            }[action]
            if allowed:
                self.send_field(mapping[action])
                result["ok"] = True
            else:
                result["blocked"] = (
                    list(gates.to_dict().get(action + "_blocked_reasons", []))
                    if gates
                    else ["状态尚未就绪"]
                )
        elif action == "start_vision":
            self.start_vision()
            result["ok"] = True
        elif action == "start_nav":
            self.start_navigation_stack()
            result["ok"] = True
        elif action in ("navigate", "go_to"):
            if not text:
                result["error"] = "navigate requires text"
            else:
                try:
                    kind, request = parse_task(text)
                except ValueError as exc:
                    result["error"] = str(exc)
                else:
                    if kind != "navigate":
                        result["error"] = "text is not a navigation command"
                    elif self.control and self.control.cruise_enabled:
                        result["ok"] = self.start_navigation_goal(
                            request,
                            confirmed=True,
                        )
                    else:
                        result["blocked"] = (
                            list(self.control.cruise_blocked_reasons)
                            if self.control
                            else ["状态尚未就绪"]
                        )
        elif action in ("cruise", "cruise_rooms"):
            if text:
                self.command_input.setText(text)
            if self.control and self.control.cruise_enabled:
                include_exit = bool(command.get("include_exit", True))
                result["ok"] = self.start_cruise(include_exit=include_exit, confirmed=True)
            else:
                result["blocked"] = (
                    list(self.control.cruise_blocked_reasons)
                    if self.control
                    else ["状态尚未就绪"]
                )
        elif action == "search":
            if text:
                self.command_input.setText(text)
            if self.control and self.control.search_enabled:
                self.execute_command()
                result["ok"] = True
            else:
                result["blocked"] = (
                    list(self.control.search_blocked_reasons)
                    if self.control
                    else ["状态尚未就绪"]
                )
        elif action == "stop":
            self.stop_all()
            result["ok"] = True
        elif action == "status":
            result["ok"] = True
        else:
            result["error"] = "unknown action"
        result["phase"] = self.field_phase
        if self.latest_snapshot is not None:
            result["snapshot"] = self.latest_snapshot.to_dict()
        temporary = CONTROL_ACK_FILE.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(CONTROL_ACK_FILE)

    def set_phase(self, phase: str) -> None:
        if phase != "ready":
            self.last_search_room = ""
        self.field_phase = phase
        labels = {
            "off": "未启动",
            "starting": "正在启动车端运行栈",
            "awaiting_ready": "车在 P1 时可点击“P1 一键定位”，再点击“定位完成”",
            "awaiting_short_goal": "请在 RViz 选择车前 0.5 m 短测点",
            "short_confirm": "短测点已选择，等待确认 GO",
            "ready": "短测完成，可以执行自动寻物",
            "return_confirm": "已选择出口点，等待确认 EXIT",
            "stopping": "正在停止任务并清理车端服务",
            "error": "导航栈异常或已停止",
        }
        self.phase_value.setText(labels.get(phase, phase))
        if self.latest_status:
            self.on_remote_status(self.latest_status)
        self.update_control_states()

    def update_control_states(self) -> None:
        field_running = self.field_runner is not None and self.field_runner.isRunning()
        search_running = self.search_task is not None and self.search_task.isRunning()
        cruise_running = self.cruise_task is not None and self.cruise_task.isRunning()
        navigation_running = (
            self.navigation_task is not None and self.navigation_task.isRunning()
        )
        task_running = search_running or cruise_running or navigation_running
        self.start_nav_button.setEnabled(not field_running)
        gates = self.control
        self.p1_pose_button.setEnabled(
            field_running and not SIMULATION and self.field_phase == "awaiting_ready"
        )
        self.ready_button.setEnabled(field_running and bool(gates and gates.ready_enabled))
        self.auto_short_button.setEnabled(
            field_running
            and not SIMULATION
            and self.field_phase == "awaiting_short_goal"
        )
        self.go_button.setEnabled(field_running and bool(gates and gates.go_enabled))
        self.exit_button.setEnabled(field_running and self.field_phase == "return_confirm")
        self.auto_exit_button.setEnabled(field_running and self.field_phase == "ready")
        self.cruise_button.setEnabled(
            field_running
            and bool(gates and gates.cruise_enabled)
            and not task_running
        )
        self.resume_button.setEnabled(self.cruise_button.isEnabled() and not SIMULATION)
        self.rviz_button.setEnabled(field_running and not SIMULATION)
        stopping = self.field_phase == "stopping"
        self.start_vision_button.setEnabled(
            not stopping and not (self.camera is not None and self.camera.isRunning())
        )
        if stopping:
            self.start_nav_button.setEnabled(False)
        self.stop_task_button.setEnabled(task_running)
        self.next_search_button.setEnabled(bool(
            field_running and gates and gates.search_enabled
            and not task_running and self.search_task is None and self.last_search_room
        ))
        self.execute_button.setEnabled(
            bool(
                gates
                and (gates.search_enabled or gates.cruise_enabled)
            )
            and field_running
            and not task_running
        )

    def stage_command(self, text: str) -> None:
        self.command_input.setText(text)
        try:
            kind, request = parse_task(text)
        except ValueError as exc:
            self.parsed.setText(f"解析失败：{exc}")
            self.log(str(exc))
            return
        if kind == "cruise":
            route = "客厅 → 书房 → 餐厅 → 卧室"
            route += " → 出口 P9"
            self.parsed.setText(f"指令已预填，尚未执行\n路线：{route}")
            self.log("已加载四房间巡航指令。完成后点击“执行当前任务”。")
            return
        if kind == "navigate":
            self.parsed.setText(
                f"指令已预填，尚未执行\n{request.label}\n"
                f"x={request.x:.2f}, y={request.y:.2f}, yaw={float(request.yaw or 0.0):.1f}°"
            )
            self.log("已加载单点导航指令。完成后点击“执行当前任务”。")
            return
        if kind != "search":
            self.parsed.setText(f"未知任务类型：{kind}")
            return
        self.parsed.setText(
            f"指令已预填，尚未执行\n房间：{request.room} · 目标：{request.object_cn}"
        )
        self.log(f"已加载指令：{request.room} / {request.object_cn}。请手动启动视觉和导航。")

    def start_navigation_stack(self) -> None:
        if self.field_runner is not None and self.field_runner.isRunning():
            self.log("导航栈已经在运行。")
            return
        self.stop_requested = False
        self.field_runner = FieldRunner()
        self.field_runner.line.connect(self.log)
        self.field_runner.phase.connect(self.on_field_phase)
        self.field_runner.exited.connect(self.on_field_exited)
        self.field_runner.start()
        self.set_phase("starting")
        self.log("正在启动车端模型、雷达、底盘、地图、AMCL 和 RViz。")

    def on_field_phase(self, phase: str) -> None:
        if phase in ("awaiting_ready", "ready", "error", "off"):
            self.poll.set_paused(False)
        self.set_phase(phase)
        messages = {
            "awaiting_ready": "车在 P1 时可点击“P1 一键定位”；也可在 RViz 设置 2D Pose Estimate，确认后点击 READY。",
            "awaiting_short_goal": "点击“自动 0.5 m 短测”，或在 RViz 点选车前空地。",
            "short_confirm": "短测目标已选择。确认周围安全后点击“短测确认 GO”。",
            "ready": "短测成功，自动寻物、单点导航和四房间巡航已解锁。",
            "return_confirm": "出口目标已选择。确认返程通道后点击“返回出口 EXIT”。",
        }
        if phase in messages:
            self.log(messages[phase])

    def on_field_exited(self, code: int) -> None:
        self.poll.set_paused(False)
        if self.stop_requested:
            if self.vision_cleanup_done:
                self.stop_requested = False
                self.set_phase("off")
            else:
                self.set_phase("stopping")
        else:
            self.set_phase("off" if code == 0 else "error")
        self.log(f"导航运行栈已退出，退出码 {code}。")
        self.update_control_states()

    def restart_rviz(self) -> None:
        if SIMULATION:
            self.log("仿真模式不启动真实 RViz。")
            return
        if self.field_runner is None or not self.field_runner.isRunning():
            self.log("导航运行栈未运行，无法单独重开 RViz。")
            return
        if self.rviz_proc is not None and self.rviz_proc.poll() is None:
            try:
                self.rviz_proc.terminate()
            except ProcessLookupError:
                pass
        try:
            run_ssh(
                "pkill -TERM -f '[r]viz2 .*field.rviz' 2>/dev/null || true",
                timeout=6,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        target, remote_options = ssh_target_and_options()
        remote = (
            "source /opt/ros/humble/setup.bash; "
            'source "$HOME/wheeltec_ros2/install/setup.bash"; '
            "export ROS_DOMAIN_ID=186 ROS_LOCALHOST_ONLY=1 "
            "QT_QPA_PLATFORM=xcb LIBGL_ALWAYS_SOFTWARE=1; "
            'exec rviz2 -d "$HOME/.local/share/r550_dec09/field/field.rviz"'
        )
        command = [
            "ssh",
            "-Y",
            "-t",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            "-o",
            "ServerAliveInterval=3",
            "-o",
            "ServerAliveCountMax=2",
            *remote_options,
            target,
            remote,
        ]
        try:
            self.rviz_proc = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            self.log("已请求重新打开 RViz。若窗口未出现，请再次点击或检查 SSH 连接。")
        except OSError as exc:
            self.log(f"重开 RViz 失败：{exc}")

    def send_field(self, text: str) -> None:
        gates = self.control
        if text == "READY" and not (gates and gates.ready_enabled):
            reasons = "；".join(gates.ready_blocked_reasons) if gates else "状态尚未就绪"
            self.log(f"READY 被阻止：{reasons}")
            return
        if text == "GO" and not (gates and gates.go_enabled):
            reasons = "；".join(gates.go_blocked_reasons) if gates else "状态尚未就绪"
            self.log(f"GO 被阻止：{reasons}")
            return
        if self.field_runner is None or not self.field_runner.send(text):
            self.log(f"{text} 未发送：导航运行栈不可用。")
            return
        self.log(f"已发送 {text}。")
        if text == "READY":
            self.set_phase("awaiting_short_goal")
        elif text == "GO":
            self.set_phase("starting")
        elif text == "EXIT":
            self.set_phase("starting")
        elif text == "EXIT_AUTO":
            self.set_phase("return_confirm")
        elif text == "SHORT":
            self.log("已请求自动生成当前车头正前方 0.5 m 短测点。")

    def start_vision(self) -> None:
        if self.camera is not None and self.camera.isRunning():
            self.log("视觉与 YOLO 已在运行。")
            return
        self.stop_requested = False
        self.camera = SimulationCameraYolo() if SIMULATION else CameraYolo()
        self.vision_cleanup_done = False
        self.camera.state.connect(self.on_camera_state)
        self.camera.log.connect(self.log)
        self.camera.frame_ready.connect(self.on_frame)
        self.camera.target_confirmed.connect(self.on_target_confirmed)
        self.camera.finished.connect(self.on_camera_thread_finished)
        self.camera.start()
        self.set_badge("yolo", STATE_WARN, "加载中")
        self.log("正在启动相机、JPEG 传输和 YOLO11s。")
        self.update_control_states()

    def on_camera_state(self, state: str, text: str) -> None:
        self.camera_state = state
        self.set_badge("yolo", state, text)
        self.update_control_states()

    def on_camera_thread_finished(self) -> None:
        self.camera = None
        self.last_camera_frame_monotonic = 0.0
        self.last_yolo_frame_monotonic = 0.0
        if not self.stop_requested:
            self.vision_restart_attempt += 1
            delay_s = min(10, 2 + self.vision_restart_attempt)
            self.set_badge("yolo", STATE_WARN, f"视频中断，{delay_s} 秒后重连")
            self.log(f"视觉链路中断，将自动重连（第 {self.vision_restart_attempt} 次）。")
            self.vision_restart_timer.start(delay_s * 1000)
        self.update_control_states()

    def restart_vision_after_failure(self) -> None:
        if self.stop_requested:
            return
        if self.camera is not None and self.camera.isRunning():
            return
        self.log("正在自动恢复相机、JPEG 传输和 YOLO。")
        self.start_vision()

    def finish_live_voice(self, message):
        self.live_busy = False
        self.log(message)

    def announce_frame(self, now, detections):
        if SIMULATION or self.stop_requested:
            return
        task = self.search_task
        if task and task.survey:
            return
        reserved = task.command.object_en if task and math.isfinite(task.view_since) else ""
        label = self.live_voice.next_label(
            now, detections, self.live_busy or USB_AUDIO_LOCK.locked(), reserved)
        if not label:
            return
        name = YOLO_NAMES_CN[label]
        room = task.command.room if reserved else ""
        self.live_busy = True
        def worker():
            try:
                path, sentence = recognition_audio(label, room)
                play_search_usb(path)
                message = f"[YOLO 语音] {sentence}"
            except Exception as exc:
                message = f"[YOLO 语音] {name} 播放失败，{exc}"
            self.live_voice_done.emit(message)
        threading.Thread(target=worker, daemon=True).start()

    def on_frame(self, image: QImage, detections: list, fps: float) -> None:
        first_frame = self.last_camera_frame_monotonic <= 0
        now = time.monotonic()
        self.last_camera_frame_monotonic = now
        self.last_yolo_frame_monotonic = now
        if first_frame:
            self.vision_restart_attempt = 0
            self.yolo_log = YoloLogWindow()
        line = self.yolo_log.collect(now, detections, fps)
        self.announce_frame(now, detections)
        if line:
            self.log(line)
            try:
                print(f"[{timestamp()}] {line}", flush=True)
            except (OSError, UnicodeError, ValueError):
                pass
        self.latest_pixmap = QPixmap.fromImage(image)
        self.camera_fps.setText(f"{fps:.1f} FPS · {len(detections)} 个目标")
        self.render_video()
        if first_frame and self.latest_status:
            self.on_remote_status(self.latest_status)

    def render_video(self) -> None:
        if self.latest_pixmap is None:
            return
        target_size = self.video.size()
        scaled = self.latest_pixmap.scaled(
            target_size,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.video.setPixmap(scaled)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.render_video()

    def on_target_confirmed(self, label: str, confidence: float) -> None:
        self.log(f"YOLO 稳定识别：{label}，置信度 {confidence:.2f}。")

    def speak(self, text: str) -> None:
        def worker() -> None:
            try:
                voice_cache.voice.speak(text)
            except Exception as exc:
                self.log(f"语音播报失败：{exc}")

        threading.Thread(target=worker, daemon=True).start()

    def speak_audio_file(self, path: Path, fallback_text: str) -> None:
        if SIMULATION:
            state = read_sim_state()
            announcements = list(state.get("announcements", []))
            announcements.append(fallback_text)
            update_sim_state(announcements=announcements)
            self.log(f"[仿真语音] {fallback_text}")
            return

        task = self.search_task
        def worker() -> None:
            since = time.monotonic()
            for play in range(2 if path.is_file() and path.stat().st_size else 1):
                if task is None or task.stop_event.is_set() or self.last_voice_task is not task:
                    return
                if play and task.camera.search_score(task.command.object_en, since) is None:
                    return
                try:
                    audio = path if path.is_file() and path.stat().st_size else voice_cache.cache(fallback_text)
                    play_search_usb(audio)
                    task.log.emit(f"[寻物语音] USB 播放完成（第 {play+1} 次） {fallback_text}")
                except Exception as exc:
                    task.log.emit(f"语音播报失败：{exc}")
                    return

        threading.Thread(target=worker, daemon=True).start()

    def continue_search(self) -> None:
        if not self.last_search_room or not self.next_search_button.isEnabled():
            return
        self.execute_command(search_only=True)

    def execute_command(self, checked=False, *, search_only=False) -> None:
        text = self.command_input.text()
        try:
            if search_only or HERE.search(text):
                kind = "search"
            else:
                kind, request = parse_task(text)
            if kind == "search":
                steps = search_steps(text, self.last_search_room)
                request = steps[0]
        except ValueError as exc:
            self.parsed.setText(f"解析失败：{exc}")
            self.log(str(exc))
            return
        if kind == "cruise":
            self.start_cruise(include_exit=True)
            return
        if kind == "navigate":
            self.start_navigation_goal(request)
            return
        if kind != "search":
            self.parsed.setText(f"未知任务类型：{kind}")
            return
        command = request
        if self.search_task is not None or any(
            t is not None and t.isRunning() for t in (self.navigation_task, self.cruise_task)
        ):
            self.log("已有任务运行中，请等待当前动作结束。")
            return
        gates = self.control
        if not (gates and gates.search_enabled):
            reasons = "；".join(gates.search_blocked_reasons) if gates else "状态尚未就绪"
            QMessageBox.warning(
                self,
                "导航尚未就绪",
                "当前不满足自动寻物条件：\n" + reasons,
            )
            return
        self.parsed.setText(f"房间：{command.room}\n目标：{command.object_cn}")
        if self.camera is None or not self.camera.isRunning():
            self.parsed.setText("请先点击“启动视觉 / YOLO”或左侧 YOLO 状态行。")
            QMessageBox.information(
                self,
                "YOLO 尚未启动",
                "请先在工作台手动启动 YOLO，再执行寻物任务。",
            )
            return
        if self.search_queue and text == self.search_queue[0].raw:
            self.search_queue.pop(0)
        else:
            self.search_queue = steps[1:]
        self.running_search_text = text
        self.last_search_room = ""
        self.next_search_button.setEnabled(False)
        if self.search_queue:
            self.log("后续寻物（逐站点击继续）：" + " → ".join(s.label for s in self.search_queue))
        self.search_task = SearchTask(command, self.camera)
        self.last_voice_task = None
        self.search_task.log.connect(self.log)
        self.search_task.result.connect(self.on_search_result)
        self.search_task.finished_with.connect(self.on_search_finished)
        self.search_task.finished.connect(self.on_search_thread_finished)
        self.last_search_result = None
        write_status_json(
            SEARCH_RESULT_FILE,
            {
                "updated_at": time.time(),
                "status": "running",
                "room": command.room,
                "object_cn": command.object_cn,
                "object_en": command.object_en,
            },
        )
        self.search_task.start()
        self.log(f"已提交寻物任务：{command.room} / {command.object_cn}。")
        self.execute_button.setEnabled(False)
        self.stop_task_button.setEnabled(True)

    def start_cruise_clicked(self) -> None:
        self.command_input.setText("巡航四个房间并返回出口")
        self.start_cruise(include_exit=True)

    def start_navigation_goal(
        self,
        command: MissionCommand,
        *,
        confirmed: bool = False,
    ) -> bool:
        if command.x is None or command.y is None:
            self.log("导航任务缺少目标坐标。")
            return False
        gates = self.control
        if not (gates and gates.cruise_enabled):
            reasons = (
                "；".join(gates.cruise_blocked_reasons)
                if gates
                else "状态尚未就绪"
            )
            QMessageBox.warning(
                self,
                "导航尚未就绪",
                "当前不满足单点导航条件：\n" + reasons,
            )
            return False
        if any(
            task is not None and task.isRunning()
            for task in (self.search_task, self.cruise_task, self.navigation_task)
        ):
            self.log("已有任务正在运行，不能同时启动单点导航。")
            return False
        if not confirmed:
            answer = QMessageBox.question(
                self,
                "确认导航目标",
                f"目标：{command.label}\n"
                f"坐标：x={command.x:.2f}, y={command.y:.2f}, "
                f"yaw={float(command.yaw or 0.0):.1f}°\n\n"
                "请确认通道已清空、定位有效并能随时使用实体急停。",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                self.log("单点导航已取消，未发车。")
                return False
        self.parsed.setText(
            f"单点导航运行中\n{command.label}\n"
            f"x={command.x:.2f}, y={command.y:.2f}"
        )
        self.navigation_task = NavigationTask(command)
        self.navigation_task.log.connect(self.log)
        self.navigation_task.finished_with.connect(self.on_navigation_finished)
        self.navigation_task.finished.connect(self.on_navigation_thread_finished)
        self.navigation_task.start()
        self.log(f"已提交单点导航：{command.label}。")
        self.execute_button.setEnabled(False)
        self.stop_task_button.setEnabled(True)
        return True

    def on_navigation_finished(self, status: str) -> None:
        text = {
            "completed": "单点导航完成",
            "stopped": "单点导航已停止",
            "failed": "单点导航失败",
        }.get(status, status)
        self.parsed.setText(text)
        self.log(text)
        self.update_control_states()

    def on_navigation_thread_finished(self) -> None:
        self.navigation_task = None
        self.update_control_states()

    def start_cruise(self, *, include_exit: bool, confirmed: bool = False, resume: bool = False) -> bool:
        gates = self.control
        if not (gates and gates.cruise_enabled):
            reasons = (
                "；".join(gates.cruise_blocked_reasons)
                if gates
                else "状态尚未就绪"
            )
            QMessageBox.warning(
                self,
                "巡航尚未就绪",
                "当前不满足四房间巡航条件：\n" + reasons,
            )
            return False
        if any(
            task is not None and task.isRunning()
            for task in (self.search_task, self.cruise_task, self.navigation_task)
        ):
            self.log("已有任务正在运行，不能同时启动四房间巡航。")
            return False
        route = "客厅 → 书房 → 卧室 → 餐厅" + (" → 出口 P9" if include_exit else "")
        if not confirmed:
            prompt = ("将从当前位置重新规划，仅前往未完成的房间和出口。规划失败的房间会安排在其他房间之后补巡。"
                      if resume else f"新巡航将替换上次断点。\n{route}")
            answer = QMessageBox.question(
                self,
                "继续上次巡航" if resume else "确认四房间巡航",
                prompt + "\n\n"
                "请确认通道已清空、定位有效并能随时使用实体急停。",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                self.log("四房间巡航已取消，未发车。")
                return False
        self.parsed.setText("正在读取车端巡航断点" if resume else "四房间巡航运行中\n" + route)
        self.cruise_task = CruiseTask(include_exit, resume=resume)
        self.cruise_task.log.connect(self.log)
        self.cruise_task.progress.connect(self.on_cruise_progress)
        self.cruise_task.finished_with.connect(self.on_cruise_finished)
        self.cruise_task.finished.connect(self.on_cruise_thread_finished)
        self.cruise_task.start()
        self.log("已提交四房间巡航任务，发车前将验证 Nav2 和速度安全链。")
        self.execute_button.setEnabled(False)
        self.stop_task_button.setEnabled(True)
        return True

    def on_cruise_progress(self, event: dict[str, Any]) -> None:
        if event.get("event") not in ("room_started", "room_arrived"):
            return
        room = str(event.get("name") or event.get("room") or "")
        index = event.get("index")
        count = event.get("count")
        action = "正在前往" if event.get("event") == "room_started" else "已到达"
        self.parsed.setText(
            f"四房间巡航\n{action}：{room}（{index}/{count}）"
        )
        if event["event"] == "room_arrived" and room in voice_cache.ROOMS:
            # A new cruise has its own task, even if it starts at the same room.
            task = self.cruise_task
            arrival = (index, room)
            if task is not None and getattr(task, "_last_spoken_arrival", None) != arrival:
                task._last_spoken_arrival = arrival
                self.speak(f"已到达{room}。")


    def on_cruise_finished(self, status: str) -> None:
        labels = {
            "completed": "四房间巡航完成",
            "stopped": "四房间巡航已停止",
            "failed": "四房间巡航失败",
        }
        text = labels.get(status, status)
        self.parsed.setText(text)
        self.log(text)
        if status == "completed":
            self.speak("四房间巡航完成。")
        self.update_control_states()

    def on_cruise_thread_finished(self) -> None:
        self.cruise_task = None
        self.update_control_states()

    def on_search_result(self, room: str, object_cn: str, confidence: float) -> None:
        if self.search_task is None or getattr(self, "last_voice_task", None) is self.search_task:
            return
        self.last_voice_task = self.search_task
        text = search_sentence(room, object_cn)
        self.log(f"目标确认：{text}（置信度 {confidence:.2f}）")
        self.parsed.setText(f"任务成功\n{room} · {object_cn} · {confidence:.2f}")
        audio_path = search_audio_path(room, object_cn)
        self.last_search_result = {
            "updated_at": time.time(),
            "status": "found",
            "room": room,
            "object_cn": object_cn,
            "confidence": round(float(confidence), 6),
            "text": text,
            "audio_path": str(audio_path),
            "audio_ready": audio_path.is_file() and audio_path.stat().st_size > 0,
        }
        write_status_json(SEARCH_RESULT_FILE, self.last_search_result)
        self.speak_audio_file(audio_path, text)

    def on_search_finished(self, reason: str) -> None:
        labels = {
            "survey_complete": "房间两圈环视结束",
            "found": "寻物成功，已提交语音播报",
            "not_found": "房间中心与 360° 环视均未找到目标",
            "navigation_failed": "导航失败，任务停止",
            "navigation_error": "导航进程异常",
            "camera_timeout": "相机没有可用画面",
            "stopped": "任务已停止",
        }
        text = labels.get(reason, reason)
        self.log(text)
        if reason == "survey_complete":
            task = self.search_task
            items = {YOLO_NAMES_CN[k]: v for k,v in task.inventory.items()}
            text = f"{task.command.room}已完成两圈，共 {len(items)} 类：" + ("、".join(items) or "未检出物品")
            self.log(text)
            self.live_voice = LiveAnnouncements()
            self.live_voice.seen.update(dict.fromkeys(task.inventory, time.monotonic()))
            payload = dict(updated_at=time.time(), status=reason, room=task.command.room,
                           items=items, detail=text, phase=self.field_phase)
        elif reason == "found" and self.last_search_result is not None:
            payload = dict(self.last_search_result)
            payload.update(
                updated_at=time.time(),
                status="found",
                detail=text,
                phase=self.field_phase,
            )
        else:
            payload = {
                "updated_at": time.time(),
                "status": reason,
                "detail": text,
                "phase": self.field_phase,
            }
        write_status_json(SEARCH_RESULT_FILE, payload)
        if reason != "found":
            self.parsed.setText(f"任务结束\n{text}")
        if reason in ("found", "not_found", "survey_complete") and self.field_phase == "ready":
            self.last_search_room = self.search_task.command.room
            next_text = self.search_queue[0].raw if self.search_queue else ""
            if self.command_input.text() == self.running_search_text:
                self.command_input.setText(next_text)
            self.command_input.setPlaceholderText("我要去书房寻找 / 在这里找鼠标 / 去书房找书")
            self.log("本次寻物结束，保持当前位置。输入或核对下一项后点击“从当前位置继续寻物”。")
        else:
            self.last_search_room = ""
        self.update_control_states()

    def on_search_thread_finished(self) -> None:
        self.search_task = None
        self.update_control_states()

    def stop_search(self) -> None:
        if self.search_task is not None and self.search_task.isRunning():
            self.search_task.stop()
            self.log("已请求停止寻物任务；等待 Nav2 取消当前目标。")

    def stop_cruise(self) -> None:
        if self.cruise_task is not None and self.cruise_task.isRunning():
            self.cruise_task.stop()
            self.log("已请求停止四房间巡航；等待车端取消当前 Nav2 目标。")

    def stop_navigation(self) -> None:
        if self.navigation_task is not None and self.navigation_task.isRunning():
            self.navigation_task.stop()
            self.log("已请求停止单点导航；等待车端取消当前 Nav2 目标。")

    def stop_current_task(self) -> None:
        self.stop_search()
        self.stop_cruise()
        self.stop_navigation()

    def stop_camera(self) -> None:
        if self.camera is not None and self.camera.isRunning():
            self.camera.stop()
            self.log("已停止本地 YOLO 视频线程。")
        if SIMULATION:
            update_sim_state(camera=False, republish=False)
            self.vision_cleanup_done = True
            self.set_badge("yolo", STATE_OFF, "未启动")
            if not (self.field_runner is not None and self.field_runner.isRunning()):
                self.stop_requested = False
                self.set_phase("off")
            return
        if self.vision_stop_worker is not None and self.vision_stop_worker.isRunning():
            return
        self.set_badge("yolo", STATE_WARN, "停止中")
        self.vision_stop_worker = VisionStopWorker()
        self.vision_stop_worker.log.connect(self.log)
        self.vision_stop_worker.completed.connect(self.on_vision_stop_completed)
        self.vision_stop_worker.finished.connect(self.on_vision_stop_thread_finished)
        self.vision_stop_worker.start()

    def on_vision_stop_completed(self, code: int) -> None:
        self.vision_cleanup_done = True
        self.set_badge("yolo", STATE_OFF, "未启动")
        if code != 0:
            self.log("相机服务停止返回非零；可能由其他程序管理。")
        if not (self.field_runner is not None and self.field_runner.isRunning()):
            self.stop_requested = False
            self.set_phase("off")

    def on_vision_stop_thread_finished(self) -> None:
        self.vision_stop_worker = None
        self.update_control_states()

    def stop_all(self) -> None:
        self.stop_requested = True
        self.stop_search()
        self.stop_cruise()
        self.stop_navigation()
        if self.field_runner is not None and self.field_runner.isRunning():
            self.field_runner.stop()
            self.log("已向导航运行栈发送 Ctrl+C，正在清理。")
        self.stop_camera()
        self.set_phase("stopping")

    def closeEvent(self, event: Any) -> None:
        self.stop_requested = True
        self.poll.stop()
        self.poll.wait(1500)
        if self.rviz_proc is not None and self.rviz_proc.poll() is None:
            try:
                self.rviz_proc.terminate()
                self.rviz_proc.wait(3000)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        try:
            run_ssh(
                "pkill -TERM -f '[r]viz2 .*field.rviz' 2>/dev/null || true",
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        if self.remote_worker is not None and self.remote_worker.isRunning():
            if not self.remote_worker.wait(6000):
                self.log("远程链路切换仍在进行，请稍后再次关闭工作台。")
                event.ignore()
                return
        if REMOTE_MANAGER is not None:
            try:
                REMOTE_MANAGER.cleanup()
            except Exception:
                pass
        if self.search_task is not None and self.search_task.isRunning():
            self.search_task.stop()
            if not self.search_task.wait(5000):
                self.log("寻物线程仍在取消目标，请稍后再次关闭工作台。")
                event.ignore()
                return
        if self.cruise_task is not None and self.cruise_task.isRunning():
            self.cruise_task.stop()
            if not self.cruise_task.wait(7000):
                self.log("巡航线程仍在取消目标，请稍后再次关闭工作台。")
                event.ignore()
                return
        if self.navigation_task is not None and self.navigation_task.isRunning():
            self.navigation_task.stop()
            if not self.navigation_task.wait(5000):
                self.log("单点导航线程仍在取消目标，请稍后再次关闭工作台。")
                event.ignore()
                return
        if self.camera is not None and self.camera.isRunning():
            self.camera.stop()
            if not self.camera.wait(5000):
                self.log("YOLO 视频线程尚未退出，请稍后再次关闭工作台。")
                event.ignore()
                return
        if self.field_runner is not None and self.field_runner.isRunning():
            self.field_runner.stop()
            if not self.field_runner.wait(6000):
                self.log("车端导航栈仍在清理，请稍后再次关闭工作台。")
                event.ignore()
                return
        if self.vision_stop_worker is None or not self.vision_stop_worker.isRunning():
            self.stop_camera()
        if self.vision_stop_worker is not None:
            if not self.vision_stop_worker.wait(27000):
                self.log("车端相机服务清理超时，请检查连接后再次关闭。")
                event.ignore()
                return
        event.accept()


def self_test() -> int:
    cases = {
        "你去寻找客厅里的香蕉": ("客厅", "香蕉"),
        "去卧室找一下手机": ("卧室", "手机"),
        "前往书房寻找书": ("书房", "书"),
        "去餐厅寻找杯子": ("餐厅", "杯子"),
        "去书房寻找键盘": ("书房", "键盘"),
        "去餐厅寻找剪刀": ("餐厅", "剪刀"),
    }
    for text, expected in cases.items():
        kind, command = parse_task(text)
        assert kind == "search"
        assert isinstance(command, MissionCommand)
        actual = (command.room, command.object_cn)
        if actual != expected:
            print(f"FAIL {text}: {actual} != {expected}")
            return 1
    for text in ("巡航四个房间", "四房间巡航并返回出口", "按顺序巡视所有房间"):
        kind, request = parse_task(text)
        if kind != "cruise":
            print(f"FAIL cruise parser: {text}")
            return 1
    for text, expected in (
        ("导航到 x=1.2 y=3.4", (1.2, 3.4)),
        ("导航到卧室", (1.519357085, 8.271653175)),
    ):
        kind, request = parse_task(text)
        if kind != "navigate" or request.x is None or request.y is None:
            print(f"FAIL navigation parser: {text}")
            return 1
        if abs(request.x - expected[0]) > 1e-6 or abs(request.y - expected[1]) > 1e-6:
            print(f"FAIL navigation coordinates: {text}")
            return 1
    rooms = load_room_coordinates()
    expected_yaws = {"客厅": 90.0, "卧室": 67.4108, "书房": -115.5858, "餐厅": 56.3099}
    for room, expected_yaw in expected_yaws.items():
        actual_yaw = float(rooms[room]["yaw"])
        if abs(actual_yaw - expected_yaw) > 0.2:
            print(f"FAIL room yaw {room}: {actual_yaw} != {expected_yaw}")
            return 1
    print("COMMAND_PARSER_OK")
    print("CRUISE_PARSER_OK")
    print("NAVIGATION_PARSER_OK")
    print("ROOM_COORDS_OK")
    return 0


def main() -> int:
    global SIMULATION
    parser = argparse.ArgumentParser(description="R550 desktop workbench")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--screenshot")
    parser.add_argument("--command", default="", help="预填寻物指令")
    parser.add_argument(
        "--start-nav",
        action="store_true",
        help="打开工作台后立即启动车端导航与定位栈（不会发车）",
    )
    parser.add_argument(
        "--start-vision",
        action="store_true",
        help="打开工作台后立即启动真实相机和 YOLO（不会发车）",
    )
    parser.add_argument(
        "--simulation",
        action="store_true",
        help="使用 Gazebo 和本地 YOLO 样图运行软件在环仿真",
    )
    parser.add_argument(
        "instruction",
        nargs="?",
        default="",
        help='直接传入寻物指令，例如："你去寻找客厅里的香蕉"',
    )
    args = parser.parse_args()
    SIMULATION = bool(args.simulation)
    if args.self_test:
        return self_test()

    application = QApplication(sys.argv)
    application.setApplicationName("R550 Workbench")
    application.setOrganizationName("R550")
    command = args.command or args.instruction
    window = MainWindow(command)
    window.show()
    if args.start_nav:
        QTimer.singleShot(1000, window.start_navigation_stack)
    if args.start_vision:
        QTimer.singleShot(1500, window.start_vision)
    if args.screenshot:
        destination = Path(args.screenshot)

        def capture() -> None:
            window.grab().save(str(destination))
            window.close()
            application.quit()

        QTimer.singleShot(4500, capture)
    return application.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
