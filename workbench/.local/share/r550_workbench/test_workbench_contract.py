"""Tests for the dependency-free R550 workbench status contract."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r550_workbench_contract as contract


NOW_M = 1000.0
NOW_U = 1_800_000_000.0


def all_live_observations(now_monotonic: float = NOW_M) -> dict[str, dict[str, object]]:
    return {
        key: {
            "process_running": True,
            "data_valid": True,
            "last_data_monotonic": now_monotonic - 0.1,
        }
        for key in contract.COMPONENT_KEYS
        if key != "connection"
    }


class WorkbenchContractTests(unittest.TestCase):
    def build(self, observations, connected=True, phase="off", source=contract.SOURCE_LIVE):
        return contract.build_snapshot(
            observations,
            connected=connected,
            source=source,
            field_phase=phase,
            sequence=7,
            now_monotonic=NOW_M,
            now_unix=NOW_U,
        )

    def test_offline_forces_all_components_unknown(self):
        observations = all_live_observations()
        snapshot = self.build(
            observations,
            connected=False,
            phase="error",
        )

        self.assertFalse(snapshot.connected)
        self.assertEqual(snapshot.component("connection").state, contract.STATE_WARN)
        for key in contract.COMPONENT_KEYS:
            if key == "connection":
                continue
            status = snapshot.component(key)
            self.assertEqual(status.state, contract.STATE_OFF)
            self.assertFalse(status.process_running)
            self.assertIsNone(status.data_valid)
            self.assertEqual(status.text, "未知")

        gates = contract.control_gates(snapshot)
        self.assertFalse(gates.ready_enabled)
        self.assertFalse(gates.go_enabled)
        self.assertFalse(gates.search_enabled)
        self.assertFalse(gates.cruise_enabled)
        self.assertFalse(gates.stop_enabled)

    def test_partial_startup_separates_process_from_data(self):
        data = {
            "connected": True,
            "camera": True,
            "republish": True,
            "remote_yolo": False,
            "base": True,
            "lidar": True,
            "scan_alive": False,
            "amcl": True,
            "map": True,
            "amcl_pose_alive": False,
            "controller": True,
            "planner": False,
            "bt": False,
            "collision": False,
            "error": "",
        }
        snapshot = contract.snapshot_from_legacy_status(
            data,
            field_phase="awaiting_ready",
            sequence=1,
            now_monotonic=NOW_M,
            now_unix=NOW_U,
        )

        camera = snapshot.component("camera")
        self.assertTrue(camera.process_running)
        self.assertIsNone(camera.data_valid)
        self.assertEqual(camera.state, contract.STATE_WARN)
        self.assertIn("未验证", camera.text)

        lidar = snapshot.component("lidar")
        self.assertTrue(lidar.process_running)
        self.assertFalse(lidar.data_valid)
        self.assertEqual(lidar.state, contract.STATE_WARN)

        localization = snapshot.component("localization")
        self.assertTrue(localization.process_running)
        self.assertFalse(localization.data_valid)
        self.assertEqual(localization.state, contract.STATE_WARN)

        nav2 = snapshot.component("nav2")
        self.assertTrue(nav2.process_running)
        self.assertFalse(nav2.data_valid)
        self.assertEqual(nav2.state, contract.STATE_WARN)
        self.assertIn("缺少", nav2.error)

        self.assertEqual(snapshot.component("yolo").state, contract.STATE_OFF)
        self.assertEqual(snapshot.component("collision").state, contract.STATE_OFF)

    def test_data_without_process_is_reported_as_inconsistent(self):
        snapshot = self.build(
            {
                "lidar": {
                    "process_running": False,
                    "data_valid": True,
                    "last_data_monotonic": NOW_M - 0.1,
                }
            },
            connected=True,
            phase="awaiting_ready",
        )
        lidar = snapshot.component("lidar")
        self.assertFalse(lidar.process_running)
        self.assertTrue(lidar.data_valid)
        self.assertEqual(lidar.state, contract.STATE_WARN)
        self.assertEqual(lidar.text, "状态不一致")

    def test_stale_data_stays_yellow_and_blocks_search(self):
        observations = all_live_observations(now_monotonic=NOW_M - 20.0)
        snapshot = self.build(observations, phase="ready")

        for key in ("base", "lidar", "localization", "nav2", "collision", "camera", "yolo"):
            status = snapshot.component(key)
            self.assertEqual(status.state, contract.STATE_WARN, key)
            self.assertTrue(status.process_running, key)
            self.assertTrue(status.data_valid, key)
            self.assertGreater(status.data_age_s or 0.0, 1.0)

        gates = contract.control_gates(snapshot)
        self.assertFalse(gates.search_enabled)
        self.assertFalse(gates.cruise_enabled)
        self.assertTrue(any("陈旧" in reason for reason in gates.blocked_reasons))
        self.assertTrue(gates.go_blocked_reasons)
        self.assertTrue(gates.search_blocked_reasons)
        self.assertTrue(gates.cruise_blocked_reasons)

    def test_normal_online_snapshot_allows_search_and_serializes(self):
        snapshot = self.build(
            all_live_observations(),
            phase="ready",
        )

        for key in contract.COMPONENT_KEYS:
            self.assertEqual(snapshot.component(key).state, contract.STATE_GOOD, key)

        gates = contract.control_gates(snapshot)
        self.assertTrue(gates.search_enabled)
        self.assertTrue(gates.cruise_enabled)
        self.assertTrue(gates.stop_enabled)
        payload = snapshot.to_dict()
        self.assertEqual(payload["schema_version"], contract.SCHEMA_VERSION)
        self.assertEqual(payload["source"], contract.SOURCE_LIVE)
        self.assertEqual(set(payload["components"]), set(contract.COMPONENT_KEYS))

        schema = contract.snapshot_json_schema()
        self.assertEqual(schema["properties"]["source"]["enum"], ["live", "simulation"])
        self.assertEqual(
            schema["properties"]["components"]["required"],
            list(contract.COMPONENT_KEYS),
        )

    def test_cruise_requires_navigation_chain_but_not_camera_or_yolo(self):
        observations = all_live_observations()
        del observations["camera"]
        del observations["yolo"]
        snapshot = self.build(observations, phase="ready")
        gates = contract.control_gates(snapshot)
        self.assertTrue(gates.cruise_enabled)
        self.assertFalse(gates.search_enabled)

    def test_simulation_injection_is_explicit_and_can_be_ready(self):
        state = {
            "connected": True,
            "base": True,
            "lidar": True,
            "scan_alive": True,
            "map": True,
            "amcl": True,
            "amcl_pose_alive": True,
            "controller": True,
            "planner": True,
            "bt": True,
            "nav2_ready": True,
            "collision": True,
            "collision_alive": True,
            "camera": True,
            "republish": True,
            "model": True,
            "phase": "ready",
        }
        local = {
            "camera_frame_monotonic": NOW_M - 0.1,
            "yolo_frame_monotonic": NOW_M - 0.1,
            "odom_monotonic": NOW_M - 0.1,
        }
        snapshot = contract.snapshot_from_simulation_state(
            state,
            sequence=12,
            now_monotonic=NOW_M,
            now_unix=NOW_U,
            local=local,
        )

        self.assertEqual(snapshot.source, contract.SOURCE_SIMULATION)
        self.assertTrue(snapshot.connected)
        self.assertTrue(contract.control_gates(snapshot).search_enabled)

        empty = contract.snapshot_from_simulation_state(
            {},
            sequence=13,
            now_monotonic=NOW_M,
            now_unix=NOW_U,
        )
        self.assertEqual(empty.source, contract.SOURCE_SIMULATION)
        self.assertFalse(empty.connected)
        self.assertEqual(empty.component("connection").state, contract.STATE_WARN)

    def test_ready_gate_requires_fresh_localization_and_scan(self):
        data = {
            "connected": True,
            "base": True,
            "lidar": True,
            "scan_alive": True,
            "map": True,
            "amcl": True,
            "amcl_pose_alive": False,
        }
        snapshot = contract.snapshot_from_legacy_status(
            data,
            field_phase="awaiting_ready",
            now_monotonic=NOW_M,
            now_unix=NOW_U,
        )
        gates = contract.control_gates(snapshot)
        self.assertFalse(gates.ready_enabled)
        self.assertTrue(any("定位/地图" in reason for reason in gates.blocked_reasons))

        data["amcl_pose_alive"] = True
        snapshot = contract.snapshot_from_legacy_status(
            data,
            field_phase="awaiting_ready",
            now_monotonic=NOW_M,
            now_unix=NOW_U,
        )
        self.assertTrue(contract.control_gates(snapshot).ready_enabled)

    def test_cache_rejects_out_of_order_and_marks_stale(self):
        cache = contract.StatusCache(max_age_s=2.0)
        older = self.build(all_live_observations(), phase="starting")
        newer = self.build(all_live_observations(), phase="ready")

        self.assertTrue(cache.update(newer))
        self.assertFalse(cache.update(older))
        view = cache.read(NOW_M + 0.5)
        self.assertFalse(view.stale)
        self.assertIs(view.snapshot, newer)
        self.assertAlmostEqual(view.age_s or 0.0, 0.5)

        stale = cache.read(NOW_M + 3.0)
        self.assertTrue(stale.stale)
        self.assertEqual(stale.reason, "状态快照已过期")

    def test_remote_line_parser_and_poll_interval(self):
        parsed = contract.parse_remote_status_lines(
            "host=wheeltec\nscan_alive=1\namcl_pose_alive=0\n"
            "scan_age_s=0.25\nstamp=123\n"
        )
        self.assertEqual(parsed["host"], "wheeltec")
        self.assertIs(parsed["scan_alive"], True)
        self.assertIs(parsed["amcl_pose_alive"], False)
        self.assertEqual(parsed["scan_age_s"], 0.25)
        self.assertEqual(parsed["stamp"], 123)

        warning = self.build(
            {"lidar": {"process_running": True, "data_valid": False}},
            phase="starting",
        )
        healthy = self.build(all_live_observations(), phase="ready")
        self.assertEqual(
            contract.recommended_poll_interval(warning),
            contract.POLL_POLICY["warning_interval_s"],
        )
        self.assertEqual(
            contract.recommended_poll_interval(healthy),
            contract.POLL_POLICY["healthy_interval_s"],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
