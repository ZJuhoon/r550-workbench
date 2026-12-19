#!/usr/bin/env python3
"""Outbound-only bridge from the R550 workbench host to the cloud gateway."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_BASE = "https://example.com/robocup"
CONTROL_FILE = Path("/tmp/r550_workbench_command.json")
ACK_FILE = Path("/tmp/r550_workbench_command_ack.json")
SEARCH_FILE = Path("/tmp/r550_workbench_search_result.json")
VISION_FILE = Path("/tmp/r550_workbench_vision_status.json")
CRUISE_FILE = Path("/tmp/r550_workbench_cruise_result.json")


def request_json(
    method: str,
    url: str,
    token: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    data = None
    headers = {
        "Authorization": "Bearer " + token,
        "Accept": "application/json",
    }
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def status_snapshot() -> dict[str, Any]:
    return {
        "search": read_json(SEARCH_FILE),
        "vision": read_json(VISION_FILE),
        "cruise": read_json(CRUISE_FILE),
    }


def publish_status(base: str, token: str, detail: str) -> None:
    request_json(
        "POST",
        base + "/api/bridge/heartbeat",
        token,
        {
            "connected": True,
            "detail": detail,
            "snapshot": status_snapshot(),
        },
    )


def execute(command: dict[str, Any], wait_seconds: float) -> tuple[bool, str, str, dict[str, Any] | None]:
    command_id = str(command["id"])
    action = str(command["action"])
    payload = {
        "id": command_id,
        "action": action,
        "text": str(command.get("text", "")),
    }
    CONTROL_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = CONTROL_FILE.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(CONTROL_FILE)
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        ack = read_json(ACK_FILE)
        if ack and str(ack.get("id", "")) == command_id:
            ok = bool(ack.get("ok"))
            if ok:
                return True, "ok", str(ack.get("detail", "")), ack
            blocked = ack.get("blocked") or ack.get("error") or "workbench rejected"
            return False, "blocked", json.dumps(blocked, ensure_ascii=False), ack
        time.sleep(0.2)
    return False, "timeout", "workbench did not acknowledge within timeout", None


def main() -> int:
    parser = argparse.ArgumentParser(description="R550 云端工作台桥接代理")
    parser.add_argument("--base-url", default=os.environ.get("ROBOCUP_CLOUD_URL", DEFAULT_BASE))
    parser.add_argument("--ack-timeout", type=float, default=12.0)
    parser.add_argument("--poll-interval", type=float, default=1.5)
    args = parser.parse_args()
    token = os.environ.get("ROBOCUP_BRIDGE_TOKEN", "")
    if len(token) < 32:
        raise SystemExit("ROBOCUP_BRIDGE_TOKEN 必须在环境中配置且至少 32 字符")
    base = args.base_url.rstrip("/")
    last_heartbeat = 0.0
    while True:
        try:
            now = time.monotonic()
            if now - last_heartbeat >= 5.0:
                publish_status(base, token, "工作台桥接在线")
                last_heartbeat = now
            response = request_json("GET", base + "/api/bridge/poll", token)
            command = response.get("command")
            if not command:
                time.sleep(args.poll_interval)
                continue
            ok, status, detail, ack = execute(command, args.ack_timeout)
            request_json(
                "POST",
                base + "/api/bridge/ack",
                token,
                {
                    "command_id": command["id"],
                    "ok": ok,
                    "status": status,
                    "detail": detail,
                    "snapshot": ack.get("snapshot") if ack else status_snapshot(),
                },
            )
        except KeyboardInterrupt:
            return 130
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            print(f"bridge retry: {exc}", flush=True)
            time.sleep(3.0)


if __name__ == "__main__":
    raise SystemExit(main())
