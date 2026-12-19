"""Pure-Python status contract for the R550 smart-search workbench.

This module intentionally has no Qt, ROS, SSH, or third-party dependency.  It
turns raw process/topic observations into one versioned snapshot that can be
rendered by the GUI, recorded for diagnostics, or replaced by deterministic
simulation input.

The important distinction is:

* ``process_running`` says that a service/process was found.
* ``data_valid`` says that the data required to trust that process was seen.
* ``data_age_s`` says how old the freshest validated data is.

Only a fresh, validated observation is rendered green.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping
import math
import time


SCHEMA_VERSION = "r550.workbench.status.v1"

STATE_OFF = "off"
STATE_WARN = "warn"
STATE_GOOD = "good"

SOURCE_LIVE = "live"
SOURCE_SIMULATION = "simulation"
VALID_SOURCES = frozenset((SOURCE_LIVE, SOURCE_SIMULATION))

COMPONENT_KEYS = (
    "connection",
    "camera",
    "yolo",
    "base",
    "lidar",
    "localization",
    "nav2",
    "collision",
)

FIELD_PHASES = (
    "off",
    "starting",
    "awaiting_ready",
    "awaiting_short_goal",
    "short_confirm",
    "ready",
    "stopping",
    "error",
)

POLL_POLICY = {
    "transition_interval_s": 0.5,
    "warning_interval_s": 0.8,
    "healthy_interval_s": 1.5,
    "offline_interval_s": 1.0,
    "connected_cache_max_age_s": 2.5,
    "maximum_ssh_probe_s": 3.0,
}


@dataclass(frozen=True)
class ComponentSpec:
    label: str
    max_data_age_s: float | None


COMPONENT_SPECS = {
    # The connection is itself a sample just produced by the transport probe.
    "connection": ComponentSpec("小车连接", 2.5),
    "camera": ComponentSpec("相机", 1.5),
    "yolo": ComponentSpec("YOLO", 2.0),
    "base": ComponentSpec("底盘/里程计", 1.0),
    "lidar": ComponentSpec("雷达/扫描", 1.0),
    "localization": ComponentSpec("定位/地图", 2.0),
    "nav2": ComponentSpec("Nav2", 2.0),
    "collision": ComponentSpec("避障监控", 1.0),
}


@dataclass(frozen=True)
class ComponentObservation:
    """One component observation.

    ``data_valid`` is deliberately tri-state:

    * ``True``: required data was received.
    * ``False``: process exists but required data is known invalid.
    * ``None``: data validity has not been measured.
    """

    process_running: bool = False
    data_valid: bool | None = None
    last_data_monotonic: float | None = None
    error: str = ""
    note: str = ""


@dataclass(frozen=True)
class ComponentStatus:
    component: str
    label: str
    state: str
    process_running: bool
    data_valid: bool | None
    data_age_s: float | None
    last_data_at_unix: float | None
    error: str
    text: str
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "label": self.label,
            "state": self.state,
            "process_running": self.process_running,
            "data_valid": self.data_valid,
            "data_age_s": self.data_age_s,
            "last_data_at_unix": self.last_data_at_unix,
            "error": self.error,
            "text": self.text,
            "note": self.note,
        }


@dataclass(frozen=True)
class StatusSnapshot:
    schema_version: str
    sequence: int
    source: str
    connected: bool
    generated_at_unix: float
    generated_at_monotonic: float
    field_phase: str
    components: Mapping[str, ComponentStatus] = field(default_factory=dict)
    global_error: str = ""

    def component(self, key: str) -> ComponentStatus:
        return self.components[key]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "sequence": self.sequence,
            "source": self.source,
            "connected": self.connected,
            "generated_at_unix": self.generated_at_unix,
            "generated_at_monotonic": self.generated_at_monotonic,
            "field_phase": self.field_phase,
            "global_error": self.global_error,
            "components": {
                key: status.to_dict()
                for key, status in self.components.items()
            },
        }


@dataclass(frozen=True)
class ControlGates:
    ready_enabled: bool
    go_enabled: bool
    search_enabled: bool
    cruise_enabled: bool
    stop_enabled: bool
    ready_blocked_reasons: tuple[str, ...] = ()
    go_blocked_reasons: tuple[str, ...] = ()
    search_blocked_reasons: tuple[str, ...] = ()
    cruise_blocked_reasons: tuple[str, ...] = ()

    @property
    def blocked_reasons(self) -> tuple[str, ...]:
        """Backward-compatible alias for search blockers."""

        return self.search_blocked_reasons

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready_enabled": self.ready_enabled,
            "go_enabled": self.go_enabled,
            "search_enabled": self.search_enabled,
            "cruise_enabled": self.cruise_enabled,
            "stop_enabled": self.stop_enabled,
            "ready_blocked_reasons": list(self.ready_blocked_reasons),
            "go_blocked_reasons": list(self.go_blocked_reasons),
            "search_blocked_reasons": list(self.search_blocked_reasons),
            "cruise_blocked_reasons": list(self.cruise_blocked_reasons),
            "blocked_reasons": list(self.search_blocked_reasons),
        }


@dataclass(frozen=True)
class CacheView:
    snapshot: StatusSnapshot | None
    age_s: float | None
    stale: bool
    reason: str


def normalize_field_phase(value: Any) -> str:
    phase = str(value or "off").strip()
    return phase if phase in FIELD_PHASES else "error"


def _as_tristate(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)


def coerce_observation(value: ComponentObservation | Mapping[str, Any] | bool | None) -> ComponentObservation:
    """Accept explicit objects and the legacy boolean/dict status payloads."""

    if isinstance(value, ComponentObservation):
        return value
    if value is None:
        return ComponentObservation()
    if isinstance(value, bool):
        return ComponentObservation(process_running=value)
    if not isinstance(value, Mapping):
        raise TypeError(f"unsupported component observation: {type(value)!r}")

    process = value.get("process_running", value.get("process", value.get("running", False)))
    data = value.get("data_valid", value.get("valid", value.get("data")))
    timestamp = value.get(
        "last_data_monotonic",
        value.get("last_data_s", value.get("timestamp_monotonic")),
    )
    error = str(value.get("error", "") or "")
    note = str(value.get("note", "") or "")
    return ComponentObservation(
        process_running=bool(process),
        data_valid=_as_tristate(data),
        last_data_monotonic=float(timestamp) if timestamp is not None else None,
        error=error,
        note=note,
    )


def _component_status(
    key: str,
    observation: ComponentObservation,
    *,
    now_monotonic: float,
    now_unix: float,
    connected: bool,
) -> ComponentStatus:
    spec = COMPONENT_SPECS[key]
    process = bool(observation.process_running)
    valid = observation.data_valid
    error = observation.error.strip()
    age: float | None = None
    last_unix: float | None = None

    if valid is True and observation.last_data_monotonic is not None:
        age = max(0.0, now_monotonic - observation.last_data_monotonic)
        last_unix = now_unix - age

    if key == "connection":
        if connected:
            return ComponentStatus(
                component=key,
                label=spec.label,
                state=STATE_GOOD,
                process_running=True,
                data_valid=True,
                data_age_s=0.0,
                last_data_at_unix=now_unix,
                error="",
                text="已连接",
                note=observation.note,
            )
        return ComponentStatus(
            component=key,
            label=spec.label,
            state=STATE_WARN,
            process_running=False,
            data_valid=False,
            data_age_s=None,
            last_data_at_unix=None,
            error=error or "无法连接小车",
            text="连接异常",
            note=observation.note,
        )

    if not connected:
        return ComponentStatus(
            component=key,
            label=spec.label,
            state=STATE_OFF,
            process_running=False,
            data_valid=None,
            data_age_s=None,
            last_data_at_unix=None,
            error="连接中断，状态未知",
            text="未知",
            note=observation.note,
        )

    if not process:
        if valid is True:
            return ComponentStatus(
                component=key,
                label=spec.label,
                state=STATE_WARN,
                process_running=False,
                data_valid=True,
                data_age_s=age,
                last_data_at_unix=last_unix,
                error="检测到数据，但没有发现对应进程",
                text="状态不一致",
                note=observation.note,
            )
        return ComponentStatus(
            component=key,
            label=spec.label,
            state=STATE_OFF,
            process_running=False,
            data_valid=False if valid is False else valid,
            data_age_s=age,
            last_data_at_unix=last_unix,
            error=error,
            text="未启动",
            note=observation.note,
        )

    if error:
        return ComponentStatus(
            component=key,
            label=spec.label,
            state=STATE_WARN,
            process_running=True,
            data_valid=valid,
            data_age_s=age,
            last_data_at_unix=last_unix,
            error=error,
            text="部分异常",
            note=observation.note,
        )

    if valid is None:
        return ComponentStatus(
            component=key,
            label=spec.label,
            state=STATE_WARN,
            process_running=True,
            data_valid=None,
            data_age_s=None,
            last_data_at_unix=None,
            error="",
            text="进程运行，数据未验证",
            note=observation.note,
        )

    if not valid:
        return ComponentStatus(
            component=key,
            label=spec.label,
            state=STATE_WARN,
            process_running=True,
            data_valid=False,
            data_age_s=age,
            last_data_at_unix=last_unix,
            error="",
            text="进程运行但无有效数据",
            note=observation.note,
        )

    if observation.last_data_monotonic is None:
        return ComponentStatus(
            component=key,
            label=spec.label,
            state=STATE_WARN,
            process_running=True,
            data_valid=True,
            data_age_s=None,
            last_data_at_unix=None,
            error="",
            text="有数据，新鲜度未测量",
            note=observation.note,
        )

    raw_age = now_monotonic - observation.last_data_monotonic
    if raw_age < -0.25:
        return ComponentStatus(
            component=key,
            label=spec.label,
            state=STATE_WARN,
            process_running=True,
            data_valid=True,
            data_age_s=age,
            last_data_at_unix=last_unix,
            error="数据时间戳位于未来",
            text="时间戳异常",
            note=observation.note,
        )

    if spec.max_data_age_s is not None and age is not None and age > spec.max_data_age_s:
        return ComponentStatus(
            component=key,
            label=spec.label,
            state=STATE_WARN,
            process_running=True,
            data_valid=True,
            data_age_s=age,
            last_data_at_unix=last_unix,
            error="",
            text=f"数据陈旧 {age:.1f}s",
            note=observation.note,
        )

    return ComponentStatus(
        component=key,
        label=spec.label,
        state=STATE_GOOD,
        process_running=True,
        data_valid=True,
        data_age_s=age,
        last_data_at_unix=last_unix,
        error="",
        text="数据有效",
        note=observation.note,
    )


def build_snapshot(
    observations: Mapping[str, ComponentObservation | Mapping[str, Any] | bool],
    *,
    connected: bool,
    source: str = SOURCE_LIVE,
    field_phase: str = "off",
    global_error: str = "",
    sequence: int = 0,
    now_monotonic: float | None = None,
    now_unix: float | None = None,
) -> StatusSnapshot:
    """Build one immutable status snapshot.

    If the transport is disconnected, every component except ``connection`` is
    forced to grey/unknown.  This prevents stale green lights after an SSH loss.
    """

    if source not in VALID_SOURCES:
        raise ValueError(f"unsupported status source: {source}")
    now_m = time.monotonic() if now_monotonic is None else float(now_monotonic)
    now_u = time.time() if now_unix is None else float(now_unix)
    phase = normalize_field_phase(field_phase)
    if phase == "error" and str(field_phase or "off").strip() not in FIELD_PHASES:
        global_error = (
            f"{global_error}; 未知导航阶段 {field_phase!r}"
            if global_error
            else f"未知导航阶段 {field_phase!r}"
        )

    statuses: dict[str, ComponentStatus] = {}
    for key in COMPONENT_KEYS:
        if key == "connection":
            observation = ComponentObservation(process_running=connected)
        else:
            observation = coerce_observation(observations.get(key))
        statuses[key] = _component_status(
            key,
            observation,
            now_monotonic=now_m,
            now_unix=now_u,
            connected=bool(connected),
        )

    return StatusSnapshot(
        schema_version=SCHEMA_VERSION,
        sequence=int(sequence),
        source=source,
        connected=bool(connected),
        generated_at_unix=now_u,
        generated_at_monotonic=now_m,
        field_phase=phase,
        components=statuses,
        global_error=global_error.strip(),
    )


def _valid_timestamp(
    valid: Any,
    now_monotonic: float,
    timestamp: Any = None,
) -> tuple[bool | None, float | None]:
    tri = _as_tristate(valid)
    if tri is not True:
        return tri, None
    if timestamp is None:
        return True, now_monotonic
    return True, float(timestamp)


def observations_from_legacy_status(
    data: Mapping[str, Any],
    *,
    now_monotonic: float | None = None,
    local: Mapping[str, Any] | None = None,
) -> dict[str, ComponentObservation]:
    """Adapt the current workbench/remote-script keys to the v1 contract.

    ``local`` can provide timestamps that only the computer-side process knows:
    ``camera_frame_monotonic``, ``yolo_frame_monotonic``, ``odom_monotonic``,
    ``nav2_ready_monotonic`` and ``collision_heartbeat_monotonic``.
    """

    now_m = time.monotonic() if now_monotonic is None else float(now_monotonic)
    local = local or {}
    ages = data.get("data_age_s", {})
    if not isinstance(ages, Mapping):
        ages = {}

    def timestamp(key: str, local_key: str, valid: bool | None) -> float | None:
        if valid is not True:
            return None
        raw_age = ages.get(key)
        if raw_age is not None:
            try:
                return now_m - max(0.0, float(raw_age))
            except (TypeError, ValueError):
                pass
        raw_local = local.get(local_key)
        if raw_local is not None:
            try:
                return float(raw_local)
            except (TypeError, ValueError):
                pass
        return now_m

    camera_any = bool(data.get("camera")) or bool(data.get("republish"))
    camera_complete = bool(data.get("camera")) and bool(data.get("republish"))
    camera_valid = _as_tristate(
        data.get("camera_frame_alive", local.get("camera_frame_valid"))
    )
    local_camera_stamp = local.get("camera_frame_monotonic")
    local_camera_fresh = False
    if local_camera_stamp is not None:
        try:
            local_camera_fresh = now_m - float(local_camera_stamp) <= 1.5
        except (TypeError, ValueError):
            local_camera_fresh = False
    if camera_valid is None and local_camera_fresh:
        camera_valid = True
    camera_error = ""
    if local_camera_fresh:
        # The computer-side renderer has a fresh decoded frame. Some robot
        # launches expose only one of the two legacy process flags, so process
        # bookkeeping alone must not override verified frame freshness.
        camera_valid = True
        camera_error = ""
    elif camera_any and not camera_complete:
        camera_valid = False
        camera_error = "相机与图像转发服务仅部分运行"

    yolo_process = bool(
        data.get("remote_yolo")
        or data.get("model")
        or local.get("yolo_process")
    )
    yolo_valid = _as_tristate(
        data.get("yolo_frame_alive", local.get("yolo_frame_valid"))
    )
    if yolo_valid is None and local.get("yolo_frame_monotonic") is not None:
        yolo_valid = True

    base_process = bool(data.get("base"))
    base_valid = _as_tristate(data.get("odom_alive", local.get("odom_valid")))
    if base_valid is None and local.get("odom_monotonic") is not None:
        base_valid = True

    lidar_process = bool(data.get("lidar"))
    lidar_valid = _as_tristate(data.get("scan_alive"))

    localization_process = bool(data.get("amcl")) and bool(data.get("map"))
    localization_valid = _as_tristate(data.get("amcl_pose_alive"))

    nav2_parts = {
        key: bool(data.get(key)) for key in ("controller", "planner", "bt")
    }
    nav2_any = any(nav2_parts.values())
    nav2_complete = all(nav2_parts.values())
    nav2_valid = _as_tristate(
        data.get("nav2_ready", local.get("nav2_ready"))
    )
    if nav2_valid is None and local.get("nav2_ready_monotonic") is not None:
        nav2_valid = True
    nav2_error = ""
    if nav2_any and not nav2_complete:
        missing = "、".join(key for key, running in nav2_parts.items() if not running)
        nav2_valid = False
        nav2_error = f"Nav2 部分进程运行，缺少 {missing}"

    collision_process = bool(data.get("collision"))
    collision_valid = _as_tristate(
        data.get("collision_alive", local.get("collision_valid"))
    )
    if collision_valid is None and local.get("collision_heartbeat_monotonic") is not None:
        collision_valid = True

    observations = {
        "camera": ComponentObservation(
            camera_any,
            camera_valid,
            timestamp("camera", "camera_frame_monotonic", camera_valid),
            error=camera_error,
        ),
        "yolo": ComponentObservation(
            yolo_process,
            yolo_valid,
            timestamp("yolo", "yolo_frame_monotonic", yolo_valid),
        ),
        "base": ComponentObservation(
            base_process,
            base_valid,
            timestamp("base", "odom_monotonic", base_valid),
        ),
        "lidar": ComponentObservation(
            lidar_process,
            lidar_valid,
            timestamp("lidar", "scan_monotonic", lidar_valid),
        ),
        "localization": ComponentObservation(
            localization_process,
            localization_valid,
            timestamp("localization", "amcl_pose_monotonic", localization_valid),
        ),
        "nav2": ComponentObservation(
            nav2_any,
            nav2_valid,
            timestamp("nav2", "nav2_ready_monotonic", nav2_valid),
            error=nav2_error,
        ),
        "collision": ComponentObservation(
            collision_process,
            collision_valid,
            timestamp(
                "collision",
                "collision_heartbeat_monotonic",
                collision_valid,
            ),
        ),
    }
    return observations


def snapshot_from_legacy_status(
    data: Mapping[str, Any],
    *,
    source: str = SOURCE_LIVE,
    field_phase: str | None = None,
    sequence: int = 0,
    now_monotonic: float | None = None,
    now_unix: float | None = None,
    local: Mapping[str, Any] | None = None,
) -> StatusSnapshot:
    now_m = time.monotonic() if now_monotonic is None else float(now_monotonic)
    now_u = time.time() if now_unix is None else float(now_unix)
    observations = observations_from_legacy_status(
        data,
        now_monotonic=now_m,
        local=local,
    )
    return build_snapshot(
        observations,
        connected=bool(data.get("connected")),
        source=source,
        field_phase=str(
            field_phase
            if field_phase is not None
            else data.get("field_phase", data.get("phase", "off"))
        ),
        global_error=str(data.get("error", "") or ""),
        sequence=sequence,
        now_monotonic=now_m,
        now_unix=now_u,
    )


def snapshot_from_simulation_state(
    state: Mapping[str, Any],
    *,
    sequence: int = 0,
    now_monotonic: float | None = None,
    now_unix: float | None = None,
    local: Mapping[str, Any] | None = None,
) -> StatusSnapshot:
    """Inject a simulation snapshot without allowing it to masquerade as live."""

    data = dict(state)
    if not data:
        data["error"] = "仿真状态尚未建立"
    return snapshot_from_legacy_status(
        data,
        source=SOURCE_SIMULATION,
        sequence=sequence,
        now_monotonic=now_monotonic,
        now_unix=now_unix,
        local=local,
    )


def _critical_reason(snapshot: StatusSnapshot, keys: tuple[str, ...]) -> list[str]:
    reasons: list[str] = []
    for key in keys:
        status = snapshot.components[key]
        if status.state == STATE_GOOD:
            continue
        detail = status.error or status.text
        reasons.append(f"{status.label}：{detail}")
    return reasons


def control_gates(snapshot: StatusSnapshot) -> ControlGates:
    """Unified phase/status gates for READY, GO and automatic search."""

    reasons: list[str] = []
    if not snapshot.connected:
        reasons.append("小车连接异常")

    ready_keys = ("lidar", "localization")
    go_keys = ("base", "lidar", "localization", "nav2", "collision")
    search_keys = go_keys + ("camera", "yolo")

    ready_reasons = list(reasons)
    if snapshot.field_phase != "awaiting_ready":
        ready_reasons.append(f"当前阶段为 {snapshot.field_phase}，不是 awaiting_ready")
    ready_reasons.extend(_critical_reason(snapshot, ready_keys))

    go_reasons = list(reasons)
    if snapshot.field_phase != "short_confirm":
        go_reasons.append(f"当前阶段为 {snapshot.field_phase}，不是 short_confirm")
    go_reasons.extend(_critical_reason(snapshot, go_keys))

    search_reasons = list(reasons)
    if snapshot.field_phase != "ready":
        search_reasons.append(f"当前阶段为 {snapshot.field_phase}，不是 ready")
    search_reasons.extend(_critical_reason(snapshot, search_keys))

    # Cruise is navigation-only: it requires the motion and safety chain, but
    # must not depend on camera/YOLO availability.
    cruise_reasons = list(reasons)
    if snapshot.field_phase != "ready":
        cruise_reasons.append(f"当前阶段为 {snapshot.field_phase}，不是 ready")
    cruise_reasons.extend(_critical_reason(snapshot, go_keys))

    # Preserve order while removing duplicate reasons.
    ready_reasons = list(dict.fromkeys(ready_reasons))
    go_reasons = list(dict.fromkeys(go_reasons))
    search_reasons = list(dict.fromkeys(search_reasons))
    cruise_reasons = list(dict.fromkeys(cruise_reasons))
    return ControlGates(
        ready_enabled=not ready_reasons,
        go_enabled=not go_reasons,
        search_enabled=not search_reasons,
        cruise_enabled=not cruise_reasons,
        stop_enabled=snapshot.connected and snapshot.field_phase not in ("off", "stopping"),
        ready_blocked_reasons=tuple(ready_reasons),
        go_blocked_reasons=tuple(go_reasons),
        search_blocked_reasons=tuple(search_reasons),
        cruise_blocked_reasons=tuple(cruise_reasons),
    )


def recommended_poll_interval(snapshot: StatusSnapshot | None) -> float:
    if snapshot is None:
        return POLL_POLICY["transition_interval_s"]
    if not snapshot.connected:
        return POLL_POLICY["offline_interval_s"]
    if any(
        status.state == STATE_WARN
        for status in snapshot.components.values()
    ):
        return POLL_POLICY["warning_interval_s"]
    return POLL_POLICY["healthy_interval_s"]


class StatusCache:
    """Sequence-aware latest-value cache for a GUI-friendly status stream."""

    def __init__(self, max_age_s: float = POLL_POLICY["connected_cache_max_age_s"]):
        self.max_age_s = float(max_age_s)
        self._latest: StatusSnapshot | None = None

    def update(self, snapshot: StatusSnapshot) -> bool:
        previous = self._latest
        if previous is not None:
            if snapshot.sequence and previous.sequence:
                if snapshot.sequence <= previous.sequence:
                    return False
            elif snapshot.generated_at_monotonic < previous.generated_at_monotonic:
                return False
        self._latest = snapshot
        return True

    def read(self, now_monotonic: float | None = None) -> CacheView:
        if self._latest is None:
            return CacheView(None, None, True, "尚无状态快照")
        now_m = time.monotonic() if now_monotonic is None else float(now_monotonic)
        age = max(0.0, now_m - self._latest.generated_at_monotonic)
        stale = age > self.max_age_s
        return CacheView(
            snapshot=self._latest,
            age_s=age,
            stale=stale,
            reason="状态快照已过期" if stale else "",
        )

    def clear(self) -> None:
        self._latest = None


def parse_remote_status_lines(text: str) -> dict[str, Any]:
    """Parse the existing ``key=value`` remote probe format."""

    result: dict[str, Any] = {}
    for raw_line in str(text).splitlines():
        key, separator, value = raw_line.strip().partition("=")
        if not separator or not key:
            continue
        if key == "host":
            result[key] = value
        elif value == "1":
            result[key] = True
        elif value == "0":
            result[key] = False
        else:
            try:
                result[key] = float(value) if "." in value else int(value)
            except ValueError:
                result[key] = value
    return result


def snapshot_json_schema() -> dict[str, Any]:
    """Return a dependency-free JSON-schema-like description for artifacts."""

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": SCHEMA_VERSION,
        "type": "object",
        "required": [
            "schema_version",
            "sequence",
            "source",
            "connected",
            "generated_at_unix",
            "generated_at_monotonic",
            "field_phase",
            "global_error",
            "components",
        ],
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "sequence": {"type": "integer", "minimum": 0},
            "source": {"enum": sorted(VALID_SOURCES)},
            "connected": {"type": "boolean"},
            "generated_at_unix": {"type": "number"},
            "generated_at_monotonic": {"type": "number"},
            "field_phase": {"enum": list(FIELD_PHASES)},
            "global_error": {"type": "string"},
            "components": {
                "type": "object",
                "required": list(COMPONENT_KEYS),
                "additionalProperties": {
                    "type": "object",
                    "required": [
                        "component",
                        "label",
                        "state",
                        "process_running",
                        "data_valid",
                        "data_age_s",
                        "last_data_at_unix",
                        "error",
                        "text",
                        "note",
                    ],
                    "properties": {
                        "state": {"enum": [STATE_OFF, STATE_WARN, STATE_GOOD]},
                        "process_running": {"type": "boolean"},
                        "data_valid": {"type": ["boolean", "null"]},
                        "data_age_s": {"type": ["number", "null"], "minimum": 0},
                        "last_data_at_unix": {"type": ["number", "null"]},
                        "error": {"type": "string"},
                        "text": {"type": "string"},
                    },
                },
            },
        },
    }
