#!/usr/bin/env python3
"""Dependency-free mission parsing and route planning for the R550."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from itertools import permutations
from typing import Iterable, Mapping


MAP_BOUNDS = {
    "min_x": -15.9,
    "max_x": 19.05,
    "min_y": -8.86,
    "max_y": 15.89,
}

DEFAULT_ROOMS = {
    "客厅": {"id": "P1", "x": 0.350858986, "y": 3.15338254, "yaw": 90.0},
    "卧室": {"id": "P5", "x": 1.519357085, "y": 8.271653175, "yaw": 67.4108},
    "书房": {"id": "P6", "x": -3.540314913, "y": 4.291636944, "yaw": -115.5858},
    "餐厅": {"id": "P7", "x": -1.792045474, "y": 8.956156731, "yaw": 56.3099},
}

DEFAULT_EXIT = {"id": "P9", "name": "比赛出口", "x": -4.134019375, "y": 7.966453075}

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
}


@dataclass(frozen=True)
class Waypoint:
    id: str
    name: str
    x: float
    y: float
    yaw: float = 0.0
    kind: str = "room"

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "x": round(self.x, 6),
            "y": round(self.y, 6),
            "yaw": round(self.yaw, 4),
            "kind": self.kind,
        }


@dataclass(frozen=True)
class MissionCommand:
    kind: str
    raw: str
    room: str = ""
    object_cn: str = ""
    object_en: str = ""
    x: float | None = None
    y: float | None = None
    yaw: float | None = None
    label: str = ""


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).replace("，", ",").replace("：", ":")


def _parse_number(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if match is None:
        return None
    value = float(match.group(1))
    return value if math.isfinite(value) else None


def target_in_bounds(x: float, y: float) -> bool:
    return (
        MAP_BOUNDS["min_x"] <= x <= MAP_BOUNDS["max_x"]
        and MAP_BOUNDS["min_y"] <= y <= MAP_BOUNDS["max_y"]
    )


def parse_mission_command(
    text: str,
    rooms: Mapping[str, Mapping[str, float | str]] | None = None,
    objects: Mapping[str, str] | None = None,
) -> MissionCommand:
    """Parse search, four-room cruise, or an explicit map-coordinate goal."""

    normalized = _normalize(text)
    room_table = rooms or DEFAULT_ROOMS
    object_table = objects or OBJECTS
    room = next((name for name in room_table if name in normalized), None)
    object_text = normalized
    for room_name in room_table:
        object_text = object_text.replace(room_name, "")
    object_cn = next((name for name in object_table if name in object_text), None)

    if room is not None and object_cn is not None:
        return MissionCommand(
            kind="search",
            raw=text.strip(),
            room=room,
            object_cn=object_cn,
            object_en=object_table[object_cn],
            label=f"{room}寻找{object_cn}",
        )

    if any(
        word in normalized
        for word in (
            "四房间巡航",
            "房间巡航",
            "开始巡航",
            "巡航",
            "巡逻",
            "巡游",
            "巡视",
            "四个房间",
            "四房间",
        )
    ):
        return MissionCommand(
            kind="cruise",
            raw=text.strip(),
            label="四房间巡航",
        )

    x = _parse_number(r"(?:x|X)(?:=|:)?(-?\d+(?:\.\d+)?)", normalized)
    y = _parse_number(r"(?:y|Y)(?:=|:)?(-?\d+(?:\.\d+)?)", normalized)
    if x is not None or y is not None:
        if x is None or y is None:
            raise ValueError("坐标导航需要同时给出 x 和 y，例如：导航到 x=1.2 y=3.4。")
        if not target_in_bounds(x, y):
            raise ValueError(f"目标 ({x:.2f}, {y:.2f}) 超出地图范围。")
        yaw = _parse_number(r"(?:yaw|朝向)(?:=|:)?(-?\d+(?:\.\d+)?)", normalized)
        return MissionCommand(
            kind="navigate",
            raw=text.strip(),
            x=x,
            y=y,
            yaw=yaw,
            label=f"导航到 ({x:.2f}, {y:.2f})",
        )

    if room is not None:
        coordinate = room_table[room]
        return MissionCommand(
            kind="navigate",
            raw=text.strip(),
            room=room,
            x=float(coordinate["x"]),
            y=float(coordinate["y"]),
            yaw=float(coordinate.get("yaw", 0.0)),
            label=f"导航到{room}",
        )

    raise ValueError(
        "无法解析任务。可输入：去客厅寻找香蕉、开始四房间巡航、"
        "或导航到 x=1.2 y=3.4。"
    )


def waypoint_from_room(
    name: str,
    value: Mapping[str, float | str],
) -> Waypoint:
    return Waypoint(
        id=str(value.get("id", name)),
        name=name,
        x=float(value["x"]),
        y=float(value["y"]),
        yaw=float(value.get("yaw", 0.0)),
        kind="room",
    )


def build_cruise_route(
    start_xy: tuple[float, float],
    rooms: Mapping[str, Mapping[str, float | str]] | None = None,
    exit_point: Mapping[str, float | str] | None = None,
    include_exit: bool = True,
) -> list[Waypoint]:
    room_table = rooms or DEFAULT_ROOMS
    exit_table = exit_point or DEFAULT_EXIT
    points = [
        waypoint_from_room(name, value)
        for name, value in room_table.items()
    ]
    exit_waypoints: tuple[Waypoint, ...] = ()
    if include_exit:
        exit_waypoints = (
            Waypoint(
                id=str(exit_table.get("id", "P9")),
                name=str(exit_table.get("name", "比赛出口")),
                x=float(exit_table["x"]),
                y=float(exit_table["y"]),
                yaw=float(exit_table.get("yaw", 0.0)),
                kind="exit",
            ),
        )
    # Four rooms have only 24 orders. Score the full route, including the leg to P9.
    candidates = (order + exit_waypoints for order in permutations(points))
    return list(min(candidates, key=lambda route: route_length(start_xy, route)))


def route_length(start_xy: tuple[float, float], route: Iterable[Waypoint]) -> float:
    points = [start_xy, *((point.x, point.y) for point in route)]
    return sum(
        math.hypot(x2 - x1, y2 - y1)
        for (x1, y1), (x2, y2) in zip(points, points[1:])
    )
