#!/usr/bin/env python3
"""Mock-only tests for r550_remote_link.

No test opens a real socket, starts a daemon, or contacts a remote host.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))

import r550_remote_link as remote  # noqa: E402


class FakeRunner(remote.CommandRunner):
    def __init__(
        self,
        tools: dict[str, str | None] | None = None,
        responses: dict[str, object] | None = None,
    ) -> None:
        self.tools = tools or {}
        self.responses = responses or {}
        self.calls: list[tuple[str, ...]] = []

    def which(self, command: str) -> str | None:
        return self.tools.get(command)

    def run(
        self, args: tuple[str, ...] | list[str], timeout: float
    ) -> remote.CommandResult:
        key = " ".join(str(item) for item in args)
        self.calls.append(tuple(str(item) for item in args))
        response = self.responses.get(key, self.responses.get("*"))
        if isinstance(response, Exception):
            raise response
        if callable(response):
            response = response()
        if isinstance(response, remote.CommandResult):
            return response
        if response is None:
            return remote.CommandResult(returncode=1)
        return remote.CommandResult(returncode=0, stdout=str(response))


class FakeTcp:
    def __init__(
        self,
        healthy: bool = True,
        latency_ms: float = 7.5,
    ) -> None:
        self.healthy = healthy
        self.latency_ms = latency_ms
        self.calls: list[tuple[str, int, float]] = []

    def __call__(
        self, host: str, port: int, timeout: float
    ) -> remote.TcpProbeResult:
        self.calls.append((host, port, timeout))
        return remote.TcpProbeResult(
            healthy=self.healthy,
            latency_ms=self.latency_ms if self.healthy else None,
            reason_code="tcp_reachable" if self.healthy else "tcp_unreachable",
            message="reachable" if self.healthy else "unreachable",
        )


def enabled_tailscale_config(ttl: float = 5.0) -> remote.RemoteLinkConfig:
    return remote.RemoteLinkConfig(
        enabled=True,
        provider=remote.PROVIDER_TAILSCALE,
        health_ttl_s=ttl,
        tailscale=remote.OverlayConfig(
            ssh_host="r550-robot",
            ssh_user="wheeltec",
            tcp_port=22,
        ),
    )


TAILSCALE_OK = json.dumps(
    {
        "BackendState": "Running",
        "Self": {
            "Online": True,
            "TailscaleIPs": ["100.64.0.12"],
        },
    }
)
SSH_G = "hostname 100.64.0.12\nport 22\nuser wheeltec\n"


class ConfigTests(unittest.TestCase):
    def test_default_config_is_disabled_and_direct(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.json"
            runner = FakeRunner(tools={"ssh": "/usr/bin/ssh"})
            manager = remote.RemoteLinkManager(path, runner=runner, tcp_checker=FakeTcp())

            status = manager.get_status()

            self.assertFalse(status["enabled"])
            self.assertEqual(status["effective_provider"], remote.PROVIDER_DIRECT)
            self.assertEqual(status["ssh_target"], "r550")
            self.assertEqual(status["camera_target"], "r550")
            self.assertEqual(runner.calls, [])

    def test_roundtrip_and_example_is_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "remote.json"
            config = enabled_tailscale_config()

            written = remote.save_config(config, path)
            loaded = remote.load_config(path)

            self.assertEqual(written, path)
            self.assertEqual(loaded, config)
            if os.name == "posix":
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)

            example_path = Path(directory) / "example.json"
            remote.write_example_config(example_path)
            example = remote.load_config(example_path)
            self.assertFalse(example.enabled)
            self.assertEqual(example.provider, remote.PROVIDER_TAILSCALE)

    def test_example_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.json"
            remote.write_example_config(path)
            with self.assertRaises(FileExistsError):
                remote.write_example_config(path)

    def test_sensitive_keys_are_rejected(self) -> None:
        result = remote.parse_config(
            {
                "version": 1,
                "enabled": False,
                "provider": "direct",
                "tailscale": {"authkey": "must-not-be-stored"},
            }
        )
        self.assertTrue(result.errors)
        self.assertIn("sensitive fields", result.errors[0])

    def test_invalid_config_returns_safe_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "remote.json"
            path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "enabled": "yes",
                        "provider": "unknown",
                        "direct": {"ssh_alias": "-oProxyCommand=bad"},
                    }
                ),
                encoding="utf-8",
            )
            manager = remote.RemoteLinkManager(
                path,
                runner=FakeRunner(tools={"ssh": "/usr/bin/ssh"}),
                tcp_checker=FakeTcp(),
            )
            status = manager.get_status()

            self.assertTrue(status["config_errors"])
            self.assertEqual(status["ssh_target"], "r550")
            self.assertEqual(status["state"], remote.STATE_OFF)


class EndpointTests(unittest.TestCase):
    def test_resolve_endpoint_parses_ssh_g(self) -> None:
        runner = FakeRunner(
            tools={"ssh": "/usr/bin/ssh"},
            responses={"ssh -G robot": SSH_G},
        )
        endpoint, warning = remote.resolve_endpoint(
            "robot", runner=runner, timeout=1.0
        )

        self.assertEqual(warning, "")
        self.assertIsNotNone(endpoint)
        assert endpoint is not None
        self.assertEqual(endpoint.host, "100.64.0.12")
        self.assertEqual(endpoint.port, 22)
        self.assertEqual(endpoint.user, "wheeltec")

    def test_resolve_endpoint_rejects_option_injection(self) -> None:
        endpoint, warning = remote.resolve_endpoint(
            "-oProxyCommand=bad",
            runner=FakeRunner(tools={"ssh": "/usr/bin/ssh"}),
        )
        self.assertIsNone(endpoint)
        self.assertIn("unsafe", warning)


class ManagerTests(unittest.TestCase):
    def _manager(
        self,
        config: remote.RemoteLinkConfig,
        runner: FakeRunner,
        tcp: FakeTcp,
    ) -> tuple[tempfile.TemporaryDirectory[str], remote.RemoteLinkManager]:
        directory = tempfile.TemporaryDirectory()
        path = Path(directory.name) / "remote.json"
        remote.save_config(config, path)
        return (
            directory,
            remote.RemoteLinkManager(
                path,
                runner=runner,
                tcp_checker=tcp,
            ),
        )

    def test_tailscale_success_selects_remote_target(self) -> None:
        runner = FakeRunner(
            tools={"tailscale": "/usr/bin/tailscale", "ssh": "/usr/bin/ssh"},
            responses={
                "/usr/bin/tailscale status --json": TAILSCALE_OK,
                "ssh -G wheeltec@r550-robot": SSH_G,
                "*": remote.CommandResult(returncode=1),
            },
        )
        tcp = FakeTcp()
        directory, manager = self._manager(
            enabled_tailscale_config(), runner, tcp
        )
        self.addCleanup(directory.cleanup)

        status = manager.start_provider()

        self.assertTrue(status["remote_active"])
        self.assertFalse(status["fallback_active"])
        self.assertEqual(status["effective_provider"], remote.PROVIDER_TAILSCALE)
        self.assertEqual(status["ssh_target"], "wheeltec@r550-robot")
        self.assertEqual(status["camera_target"], "wheeltec@r550-robot")
        self.assertEqual(status["latency_ms"], 7.5)
        self.assertEqual(tcp.calls[-1][:2], ("100.64.0.12", 22))

    def test_missing_tailscale_falls_back_to_direct(self) -> None:
        runner = FakeRunner(
            tools={"ssh": "/usr/bin/ssh"},
            responses={"*": remote.CommandResult(returncode=1)},
        )
        directory, manager = self._manager(
            enabled_tailscale_config(), runner, FakeTcp()
        )
        self.addCleanup(directory.cleanup)

        status = manager.start_provider()

        self.assertFalse(status["remote_active"])
        self.assertTrue(status["fallback_active"])
        self.assertEqual(status["effective_provider"], remote.PROVIDER_DIRECT)
        self.assertEqual(status["ssh_target"], "r550")
        self.assertEqual(status["reason_code"], "tailscale_missing")
        self.assertTrue(status["manual_actions"])

    def test_probe_exception_never_breaks_ssh_target(self) -> None:
        runner = FakeRunner(
            tools={"tailscale": "/usr/bin/tailscale", "ssh": "/usr/bin/ssh"},
            responses={"*": RuntimeError("probe exploded")},
        )
        directory, manager = self._manager(
            enabled_tailscale_config(), runner, FakeTcp()
        )
        self.addCleanup(directory.cleanup)

        status = manager.start_provider()

        self.assertEqual(manager.ssh_target(), "r550")
        self.assertEqual(manager.camera_target(), "r550")
        self.assertEqual(status["reason_code"], "probe_exception")
        self.assertTrue(status["fallback_active"])

    def test_lost_remote_health_automatically_falls_back(self) -> None:
        responses: dict[str, object] = {
            "/usr/bin/tailscale status --json": TAILSCALE_OK,
            "ssh -G wheeltec@r550-robot": SSH_G,
        }
        runner = FakeRunner(
            tools={"tailscale": "/usr/bin/tailscale", "ssh": "/usr/bin/ssh"},
            responses=responses,
        )
        directory, manager = self._manager(
            enabled_tailscale_config(ttl=0.0), runner, FakeTcp()
        )
        self.addCleanup(directory.cleanup)
        self.assertTrue(manager.start_provider()["remote_active"])

        responses["/usr/bin/tailscale status --json"] = remote.CommandResult(
            returncode=1
        )
        status = manager.get_status(force_probe=True)

        self.assertFalse(status["remote_active"])
        self.assertTrue(status["fallback_active"])
        self.assertEqual(status["ssh_target"], "r550")
        self.assertEqual(status["reason_code"], "tailscale_not_ready")

    def test_stop_provider_returns_direct_without_stopping_daemon(self) -> None:
        runner = FakeRunner(
            tools={"tailscale": "/usr/bin/tailscale", "ssh": "/usr/bin/ssh"},
            responses={
                "/usr/bin/tailscale status --json": TAILSCALE_OK,
                "ssh -G wheeltec@r550-robot": SSH_G,
            },
        )
        directory, manager = self._manager(
            enabled_tailscale_config(), runner, FakeTcp()
        )
        self.addCleanup(directory.cleanup)
        self.assertTrue(manager.start_provider()["remote_active"])

        status = manager.stop_provider()

        self.assertFalse(status["remote_active"])
        self.assertEqual(status["ssh_target"], "r550")
        self.assertFalse(
            any("systemctl" in " ".join(call) for call in runner.calls)
        )

    def test_zerotier_network_and_endpoint_are_checked(self) -> None:
        config = remote.RemoteLinkConfig(
            enabled=True,
            provider=remote.PROVIDER_ZEROTIER,
            zerotier=remote.OverlayConfig(
                ssh_host="r550-zt",
                ssh_user="wheeltec",
                expected_ip="10.144.0.9",
                network_id="8056c2e21c000001",
            ),
        )
        runner = FakeRunner(
            tools={"zerotier-cli": "/usr/bin/zerotier-cli", "ssh": "/usr/bin/ssh"},
            responses={
                "/usr/bin/zerotier-cli -j info": json.dumps(
                    {"online": True}
                ),
                "/usr/bin/zerotier-cli listnetworks -j": json.dumps(
                    [{"id": "8056c2e21c000001", "status": "OK"}]
                ),
                "ssh -G wheeltec@r550-zt": (
                    "hostname 10.144.0.9\nport 22\nuser wheeltec\n"
                ),
            },
        )
        directory, manager = self._manager(config, runner, FakeTcp())
        self.addCleanup(directory.cleanup)

        status = manager.start_provider()

        self.assertTrue(status["remote_active"])
        self.assertEqual(status["ssh_target"], "wheeltec@r550-zt")
        self.assertTrue(status["probe"]["details"]["network_ok"])

    def test_reverse_tunnel_is_manual_and_read_only(self) -> None:
        config = remote.RemoteLinkConfig(
            enabled=True,
            provider=remote.PROVIDER_REVERSE_TUNNEL,
            reverse_tunnel=remote.ReverseTunnelConfig(
                relay_host="relay.example.com",
                relay_user="relayuser",
                remote_port=22022,
            ),
        )
        runner = FakeRunner(tools={"ssh": "/usr/bin/ssh"})
        directory, manager = self._manager(
            config, runner, FakeTcp(healthy=False)
        )
        self.addCleanup(directory.cleanup)

        status = manager.start_provider()

        self.assertTrue(status["fallback_active"])
        self.assertEqual(status["ssh_target"], "r550")
        self.assertTrue(
            any("Manually start" in item for item in status["manual_actions"])
        )
        self.assertFalse(
            any(call and call[0] == "autossh" for call in runner.calls)
        )

    def test_reverse_tunnel_exposes_local_ssh_port(self) -> None:
        config = remote.RemoteLinkConfig(
            enabled=True,
            provider=remote.PROVIDER_REVERSE_TUNNEL,
            reverse_tunnel=remote.ReverseTunnelConfig(
                local_port=22022,
                ssh_user="wheeltec",
                relay_host="relay.example.com",
                relay_user="relayuser",
                remote_port=22022,
            ),
        )
        runner = FakeRunner(tools={"ssh": "/usr/bin/ssh"})
        directory, manager = self._manager(
            config, runner, FakeTcp(healthy=True)
        )
        self.addCleanup(directory.cleanup)

        status = manager.start_provider()

        self.assertTrue(status["remote_active"])
        self.assertEqual(status["ssh_target"], "wheeltec@127.0.0.1")
        self.assertEqual(manager.ssh_target(), "wheeltec@127.0.0.1")
        self.assertEqual(manager.camera_target(), "wheeltec@127.0.0.1")
        self.assertEqual(manager.ssh_options(), ["-p", "22022"])

    def test_manager_recovers_from_unexpected_exception(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "remote.json"
        remote.save_config(enabled_tailscale_config(), path)

        class BrokenTcp:
            def __call__(self, host: str, port: int, timeout: float) -> object:
                raise socket.error("unexpected socket failure")

        manager = remote.RemoteLinkManager(
            path,
            runner=FakeRunner(
                tools={"tailscale": "/usr/bin/tailscale", "ssh": "/usr/bin/ssh"},
                responses={
                    "/usr/bin/tailscale status --json": TAILSCALE_OK,
                    "ssh -G wheeltec@r550-robot": SSH_G,
                },
            ),
            tcp_checker=BrokenTcp(),  # type: ignore[arg-type]
        )

        status = manager.start_provider()

        self.assertEqual(manager.ssh_target(), "r550")
        self.assertTrue(status["fallback_active"])
        self.assertEqual(status["reason_code"], "probe_exception")


if __name__ == "__main__":
    unittest.main(verbosity=2)
