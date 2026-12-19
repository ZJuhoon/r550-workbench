#!/usr/bin/env python3
"""Automated end-to-end workbench test in Gazebo software-in-the-loop mode."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

sys.path.insert(0, str(Path.home() / ".local/share/r550_workbench"))
import r550_workbench as workbench


def main() -> int:
    workbench.SIMULATION = True
    app = QApplication([])
    window = workbench.MainWindow("你去寻找客厅里的杯子")
    window.show()
    started_at = time.monotonic()
    flags = {
        "nav_started": False,
        "ready_sent": False,
        "go_sent": False,
        "vision_started": False,
        "search_started": False,
        "finished": False,
    }
    last_phase = ""

    def fail(message: str) -> None:
        print(f"SIM_TEST_FAIL {message}", flush=True)
        flags["finished"] = True
        QTimer.singleShot(200, app.quit)

    def tick() -> None:
        nonlocal last_phase
        if flags["finished"]:
            return
        if time.monotonic() - started_at > 75:
            fail("timeout")
            return
        if not flags["nav_started"]:
            flags["nav_started"] = True
            window.start_navigation_stack()
            return
        phase = window.field_phase
        if phase != last_phase:
            last_phase = phase
            print(
                f"SIM_PHASE {phase} camera={window.camera_state} "
                f"log={window.log_box.toPlainText().splitlines()[-1:]}",
                flush=True,
            )
        if (
            phase == "awaiting_ready"
            and window.control is not None
            and window.control.ready_enabled
            and not flags["ready_sent"]
        ):
            flags["ready_sent"] = True
            print("SIM_ACTION READY", flush=True)
            window.send_field("READY")
            return
        if (
            phase == "short_confirm"
            and window.control is not None
            and window.control.go_enabled
            and not flags["go_sent"]
        ):
            flags["go_sent"] = True
            print("SIM_ACTION GO", flush=True)
            window.send_field("GO")
            return
        if phase == "ready" and not flags["vision_started"]:
            flags["vision_started"] = True
            print("SIM_ACTION START_VISION", flush=True)
            window.start_vision()
            return
        if (
            phase == "ready"
            and window.camera_state == workbench.STATE_GOOD
            and window.control is not None
            and window.control.search_enabled
            and not flags["search_started"]
        ):
            flags["search_started"] = True
            print("SIM_ACTION EXECUTE_SEARCH", flush=True)
            window.execute_command()
            return
        parsed = window.parsed.text()
        if parsed.startswith("任务成功"):
            state = workbench.read_sim_state()
            announcements = state.get("announcements", [])
            expected = "我在客厅找到了一个杯子。"
            if expected not in announcements:
                fail(f"missing announcement: {announcements}")
                return
            report = {
                "result": "PASS",
                "parsed": parsed,
                "phase": phase,
                "state": state,
                "log_tail": window.log_box.toPlainText().splitlines()[-120:],
                "elapsed_s": round(time.monotonic() - started_at, 2),
            }
            Path("/tmp/r550_workbench_sim_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            window.grab().save("/tmp/r550_workbench_sim_test.png")
            print(
                "SIM_TEST_PASS "
                + json.dumps(
                    {
                        "announcement": expected,
                        "elapsed_s": report["elapsed_s"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            flags["finished"] = True
            window.stop_all()
            QTimer.singleShot(8000, app.quit)
            return

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(250)
    code = app.exec_()
    window.poll.stop()
    window.poll.wait(1500)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
