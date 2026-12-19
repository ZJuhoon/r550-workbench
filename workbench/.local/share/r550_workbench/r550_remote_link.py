#!/usr/bin/env python3
"""Optional remote-link manager for the R550 workbench.

The default and safest mode is the existing same-hotspot SSH alias. Remote
providers are opt-in, read-only probes unless the user has already configured
an overlay network. This module never edits routes, DNS, or ~/.ssh/config and
never starts a long-running service.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Iterable, Mapping


CONFIG_VERSION = 1
DEFAULT_CONFIG_PATH = Path(
    os.environ.get("R550_REMOTE_CONFIG", "~/.config/r550/remote_link.json")
).expanduser()

PROVIDER_DIRECT = "direct"
PROVIDER_TAILSCALE = "tailscale"
PROVIDER_ZEROTIER = "zerotier"
PROVIDER_REVERSE_TUNNEL = "reverse_tunnel"
PROVIDERS = (
    PROVIDER_DIRECT,
    PROVIDER_TAILSCALE,
    PROVIDER_ZEROTIER,
    PROVIDER_REVERSE_TUNNEL,
)

STATE_OFF = "off"
STATE_GOOD = "good"
STATE_WARN = "warn"
STATE_ERROR = "error"

_SAFE_TARGET = re.compile(r"^[A-Za-z0-9_.:@%+\-\[\]]+$")
_SAFE_USER = re.compile(r"^[A-Za-z0-9_.\-]+$")
_ZEROTIER_NETWORK_ID = re.compile(r"^[0-9a-fA-F]{16}$")
_SENSITIVE_KEY_MARKERS = (
    "password",
    "passwd",
    "secret",
    "token",
    "private_key",
    "privatekey",
    "auth_key",
    "authkey",
)


class RemoteLinkConfigError(ValueError):
    """Raised when an explicit configuration write is unsafe or invalid."""


@dataclass(frozen=True)
class DirectConfig:
    ssh_alias: str = "r550"
    camera_alias: str = "r550"


@dataclass(frozen=True)
class OverlayConfig:
    ssh_host: str = ""
    ssh_user: str = ""
    tcp_port: int = 22
    expected_ip: str = ""
    network_id: str = ""


@dataclass(frozen=True)
class ReverseTunnelConfig:
    local_host: str = "127.0.0.1"
    local_port: int = 22022
    ssh_user: str = "wheeltec"
    relay_host: str = ""
    relay_user: str = ""
    remote_port: int = 0


@dataclass(frozen=True)
class RemoteLinkConfig:
    enabled: bool = False
    provider: str = PROVIDER_DIRECT
    fallback: str = PROVIDER_DIRECT
    probe_timeout_s: float = 2.5
    health_ttl_s: float = 5.0
    direct: DirectConfig = field(default_factory=DirectConfig)
    tailscale: OverlayConfig = field(
        default_factory=lambda: OverlayConfig(tcp_port=22)
    )
    zerotier: OverlayConfig = field(
        default_factory=lambda: OverlayConfig(tcp_port=22)
    )
    reverse_tunnel: ReverseTunnelConfig = field(
        default_factory=ReverseTunnelConfig
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": CONFIG_VERSION,
            "enabled": self.enabled,
            "provider": self.provider,
            "fallback": self.fallback,
            "probe_timeout_s": self.probe_timeout_s,
            "health_ttl_s": self.health_ttl_s,
            "direct": {
                "ssh_alias": self.direct.ssh_alias,
                "camera_alias": self.direct.camera_alias,
            },
            "tailscale": {
                "ssh_host": self.tailscale.ssh_host,
                "ssh_user": self.tailscale.ssh_user,
                "tcp_port": self.tailscale.tcp_port,
                "expected_ip": self.tailscale.expected_ip,
            },
            "zerotier": {
                "ssh_host": self.zerotier.ssh_host,
                "ssh_user": self.zerotier.ssh_user,
                "tcp_port": self.zerotier.tcp_port,
                "expected_ip": self.zerotier.expected_ip,
                "network_id": self.zerotier.network_id,
            },
            "reverse_tunnel": {
                "local_host": self.reverse_tunnel.local_host,
                "local_port": self.reverse_tunnel.local_port,
                "ssh_user": self.reverse_tunnel.ssh_user,
                "relay_host": self.reverse_tunnel.relay_host,
                "relay_user": self.reverse_tunnel.relay_user,
                "remote_port": self.reverse_tunnel.remote_port,
            },
        }


@dataclass(frozen=True)
class ConfigLoadResult:
    config: RemoteLinkConfig
    errors: tuple[str, ...] = ()
    path_exists: bool = False


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    error: str = ""


class CommandRunner:
    """Small injectable wrapper around read-only subprocess probes."""

    def which(self, command: str) -> str | None:
        return shutil.which(command)

    def run(self, args: Iterable[str], timeout: float) -> CommandResult:
        command = [str(item) for item in args]
        env = os.environ.copy()
        env.setdefault("LC_ALL", "C")
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
                stdin=subprocess.DEVNULL,
                env=env,
            )
            return CommandResult(
                returncode=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
            )
        except subprocess.TimeoutExpired:
            return CommandResult(returncode=124, timed_out=True)
        except OSError as exc:
            return CommandResult(returncode=127, error=str(exc))


@dataclass(frozen=True)
class TcpProbeResult:
    healthy: bool
    latency_ms: float | None
    reason_code: str
    message: str


@dataclass(frozen=True)
class Endpoint:
    target: str
    host: str
    port: int
    user: str
    source: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "source": self.source,
        }


@dataclass(frozen=True)
class ProbeResult:
    provider: str
    available: bool
    healthy: bool
    latency_ms: float | None
    reason_code: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)
    manual_actions: tuple[str, ...] = ()
    checked_at: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "available": self.available,
            "healthy": self.healthy,
            "latency_ms": self.latency_ms,
            "reason_code": self.reason_code,
            "message": self.message,
            "details": dict(self.details),
            "manual_actions": list(self.manual_actions),
            "checked_at": self.checked_at,
        }


def tcp_probe(host: str, port: int, timeout: float) -> TcpProbeResult:
    if not host:
        return TcpProbeResult(
            False, None, "endpoint_missing", "SSH endpoint is not configured"
        )
    started = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return TcpProbeResult(
                True,
                latency_ms,
                "tcp_reachable",
                f"{host}:{port} is reachable",
            )
    except socket.timeout:
        return TcpProbeResult(
            False,
            None,
            "tcp_timeout",
            f"TCP connection to {host}:{port} timed out",
        )
    except OSError as exc:
        return TcpProbeResult(
            False,
            None,
            "tcp_unreachable",
            f"TCP connection to {host}:{port} failed: {exc}",
        )


def _scan_sensitive_keys(value: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            name = str(key)
            path = f"{prefix}.{name}" if prefix else name
            lowered = name.lower().replace("-", "_")
            if any(marker in lowered for marker in _SENSITIVE_KEY_MARKERS):
                found.append(path)
            found.extend(_scan_sensitive_keys(item, path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_scan_sensitive_keys(item, f"{prefix}[{index}]"))
    return found


def _safe_text(
    value: Any,
    default: str,
    name: str,
    errors: list[str],
    *,
    user_name: bool = False,
    allow_empty: bool = True,
) -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        errors.append(f"{name} must be a string")
        return default
    text = value.strip()
    if not text:
        if allow_empty:
            return ""
        errors.append(f"{name} must not be empty")
        return default
    if len(text) > 255 or text.startswith("-") or any(ch.isspace() for ch in text):
        errors.append(f"{name} contains an unsafe or invalid value")
        return default
    pattern = _SAFE_USER if user_name else _SAFE_TARGET
    if not pattern.fullmatch(text):
        errors.append(f"{name} contains unsupported characters")
        return default
    return text


def _port(
    value: Any,
    default: int,
    name: str,
    errors: list[str],
    *,
    allow_zero: bool = False,
) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        errors.append(f"{name} must be an integer")
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        errors.append(f"{name} must be an integer")
        return default
    minimum = 0 if allow_zero else 1
    if not minimum <= parsed <= 65535:
        errors.append(f"{name} must be between {minimum} and 65535")
        return default
    return parsed


def _as_mapping(value: Any, name: str, errors: list[str]) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        errors.append(f"{name} must be an object")
        return {}
    return value


def parse_config(raw: Any) -> ConfigLoadResult:
    errors: list[str] = []
    if not isinstance(raw, Mapping):
        return ConfigLoadResult(
            RemoteLinkConfig(),
            ("configuration root must be a JSON object",),
            True,
        )

    sensitive = _scan_sensitive_keys(raw)
    if sensitive:
        errors.append(
            "sensitive fields are not allowed in this config: "
            + ", ".join(sorted(sensitive))
        )

    version = raw.get("version", CONFIG_VERSION)
    if version != CONFIG_VERSION:
        errors.append(f"unsupported config version: {version!r}")

    enabled_value = raw.get("enabled", False)
    if not isinstance(enabled_value, bool):
        errors.append("enabled must be true or false")
        enabled = False
    else:
        enabled = enabled_value

    provider_value = str(raw.get("provider", PROVIDER_DIRECT)).strip().lower()
    if provider_value not in PROVIDERS:
        errors.append(f"unsupported provider: {provider_value!r}")
        provider = PROVIDER_DIRECT
    else:
        provider = provider_value

    fallback_value = str(raw.get("fallback", PROVIDER_DIRECT)).strip().lower()
    if fallback_value != PROVIDER_DIRECT:
        errors.append("only direct fallback is supported")
        fallback = PROVIDER_DIRECT
    else:
        fallback = fallback_value

    timeout_value = raw.get("probe_timeout_s", 2.5)
    try:
        probe_timeout_s = float(timeout_value)
    except (TypeError, ValueError):
        errors.append("probe_timeout_s must be a number")
        probe_timeout_s = 2.5
    if not 0.2 <= probe_timeout_s <= 30.0:
        errors.append("probe_timeout_s must be between 0.2 and 30 seconds")
        probe_timeout_s = 2.5

    ttl_value = raw.get("health_ttl_s", 5.0)
    try:
        health_ttl_s = float(ttl_value)
    except (TypeError, ValueError):
        errors.append("health_ttl_s must be a number")
        health_ttl_s = 5.0
    if not 0.0 <= health_ttl_s <= 3600.0:
        errors.append("health_ttl_s must be between 0 and 3600 seconds")
        health_ttl_s = 5.0

    direct_raw = _as_mapping(raw.get("direct"), "direct", errors)
    direct = DirectConfig(
        ssh_alias=_safe_text(
            direct_raw.get("ssh_alias"),
            "r550",
            "direct.ssh_alias",
            errors,
            allow_empty=False,
        ),
        camera_alias=_safe_text(
            direct_raw.get("camera_alias"),
            "r550",
            "direct.camera_alias",
            errors,
            allow_empty=False,
        ),
    )

    tailscale_raw = _as_mapping(raw.get("tailscale"), "tailscale", errors)
    zerotier_raw = _as_mapping(raw.get("zerotier"), "zerotier", errors)
    reverse_raw = _as_mapping(
        raw.get("reverse_tunnel"), "reverse_tunnel", errors
    )

    network_id = _safe_text(
        zerotier_raw.get("network_id"),
        "",
        "zerotier.network_id",
        errors,
    )
    if network_id and not _ZEROTIER_NETWORK_ID.fullmatch(network_id):
        errors.append("zerotier.network_id must be 16 hexadecimal characters")
        network_id = ""

    tailscale = OverlayConfig(
        ssh_host=_safe_text(
            tailscale_raw.get("ssh_host"),
            "",
            "tailscale.ssh_host",
            errors,
        ),
        ssh_user=_safe_text(
            tailscale_raw.get("ssh_user"),
            "",
            "tailscale.ssh_user",
            errors,
            user_name=True,
        ),
        tcp_port=_port(
            tailscale_raw.get("tcp_port"),
            22,
            "tailscale.tcp_port",
            errors,
        ),
        expected_ip=_safe_text(
            tailscale_raw.get("expected_ip"),
            "",
            "tailscale.expected_ip",
            errors,
        ),
    )
    zerotier = OverlayConfig(
        ssh_host=_safe_text(
            zerotier_raw.get("ssh_host"),
            "",
            "zerotier.ssh_host",
            errors,
        ),
        ssh_user=_safe_text(
            zerotier_raw.get("ssh_user"),
            "",
            "zerotier.ssh_user",
            errors,
            user_name=True,
        ),
        tcp_port=_port(
            zerotier_raw.get("tcp_port"),
            22,
            "zerotier.tcp_port",
            errors,
        ),
        expected_ip=_safe_text(
            zerotier_raw.get("expected_ip"),
            "",
            "zerotier.expected_ip",
            errors,
        ),
        network_id=network_id,
    )
    reverse_tunnel = ReverseTunnelConfig(
        local_host=_safe_text(
            reverse_raw.get("local_host"),
            "127.0.0.1",
            "reverse_tunnel.local_host",
            errors,
            allow_empty=False,
        ),
        local_port=_port(
            reverse_raw.get("local_port"),
            22022,
            "reverse_tunnel.local_port",
            errors,
        ),
        ssh_user=_safe_text(
            reverse_raw.get("ssh_user"),
            "wheeltec",
            "reverse_tunnel.ssh_user",
            errors,
            user_name=True,
        ),
        relay_host=_safe_text(
            reverse_raw.get("relay_host"),
            "",
            "reverse_tunnel.relay_host",
            errors,
        ),
        relay_user=_safe_text(
            reverse_raw.get("relay_user"),
            "",
            "reverse_tunnel.relay_user",
            errors,
            user_name=True,
        ),
        remote_port=_port(
            reverse_raw.get("remote_port"),
            0,
            "reverse_tunnel.remote_port",
            errors,
            allow_zero=True,
        ),
    )

    config = RemoteLinkConfig(
        enabled=enabled,
        provider=provider,
        fallback=fallback,
        probe_timeout_s=probe_timeout_s,
        health_ttl_s=health_ttl_s,
        direct=direct,
        tailscale=tailscale,
        zerotier=zerotier,
        reverse_tunnel=reverse_tunnel,
    )
    return ConfigLoadResult(config, tuple(errors), True)


def load_config_diagnostics(path: Path | str | None = None) -> ConfigLoadResult:
    config_path = Path(path).expanduser() if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        return ConfigLoadResult(RemoteLinkConfig(), (), False)
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        return ConfigLoadResult(
            RemoteLinkConfig(),
            (f"cannot read config: {exc}",),
            True,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        return ConfigLoadResult(
            RemoteLinkConfig(),
            (f"invalid JSON config: {exc}",),
            True,
        )
    result = parse_config(raw)
    return ConfigLoadResult(result.config, result.errors, True)


def load_config(path: Path | str | None = None) -> RemoteLinkConfig:
    return load_config_diagnostics(path).config


def save_config(config: RemoteLinkConfig, path: Path | str | None = None) -> Path:
    config_path = Path(path).expanduser() if path is not None else DEFAULT_CONFIG_PATH
    payload = config.to_dict()
    validation = parse_config(payload)
    if validation.errors:
        raise RemoteLinkConfigError("; ".join(validation.errors))
    config_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{config_path.name}.",
        suffix=".tmp",
        dir=str(config_path.parent),
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary_name, 0o600)
        os.replace(temporary_name, config_path)
        os.chmod(config_path, 0o600)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    return config_path


def write_example_config(
    path: Path | str | None = None, *, overwrite: bool = False
) -> Path:
    config_path = Path(path).expanduser() if path is not None else DEFAULT_CONFIG_PATH
    if config_path.exists() and not overwrite:
        raise FileExistsError(str(config_path))
    example = RemoteLinkConfig(
        enabled=False,
        provider=PROVIDER_TAILSCALE,
        tailscale=OverlayConfig(
            ssh_host="r550-robot",
            ssh_user="wheeltec",
            tcp_port=22,
            expected_ip="",
        ),
    )
    return save_config(example, config_path)


def _target_with_user(host: str, user: str) -> str:
    if user and "@" not in host:
        return f"{user}@{host}"
    return host


def resolve_endpoint(
    target: str,
    *,
    fallback_port: int = 22,
    source: str = "direct",
    runner: CommandRunner | None = None,
    timeout: float = 2.5,
) -> tuple[Endpoint | None, str]:
    runner = runner or CommandRunner()
    if not target:
        return None, "SSH target is not configured"
    if target.startswith("-") or any(ch.isspace() for ch in target):
        return None, "SSH target contains unsafe characters"

    if runner.which("ssh") is None:
        return (
            Endpoint(target, target, fallback_port, "", source),
            "ssh command not found; using unresolved target",
        )

    result = runner.run(["ssh", "-G", target], timeout)
    if result.returncode != 0 or result.timed_out:
        return (
            Endpoint(target, target, fallback_port, "", source),
            "ssh -G failed; using unresolved target",
        )

    hostname = target
    port = fallback_port
    user = ""
    for raw_line in result.stdout.splitlines():
        key, separator, value = raw_line.partition(" ")
        if not separator:
            continue
        value = value.strip()
        if key == "hostname" and value:
            hostname = value
        elif key == "port":
            try:
                port = int(value)
            except ValueError:
                pass
        elif key == "user":
            user = value
    return Endpoint(target, hostname, port, user, source), ""


def _endpoint_from_config(
    config: OverlayConfig,
    *,
    source: str,
    runner: CommandRunner,
    timeout: float,
) -> tuple[Endpoint | None, str]:
    target = _target_with_user(config.ssh_host, config.ssh_user)
    return resolve_endpoint(
        target,
        fallback_port=config.tcp_port,
        source=source,
        runner=runner,
        timeout=timeout,
    )


def _parse_json_output(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        raise ValueError("empty JSON output")
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        object_start = min(
            (index for index in (stripped.find("{"), stripped.find("[")) if index >= 0),
            default=-1,
        )
        if object_start < 0:
            raise
        return json.loads(stripped[object_start:])


class RemoteProvider:
    kind = ""

    def __init__(
        self,
        runner: CommandRunner,
        tcp_checker: Callable[[str, int, float], TcpProbeResult],
    ) -> None:
        self.runner = runner
        self.tcp_checker = tcp_checker

    def endpoint(
        self, config: RemoteLinkConfig, _timeout: float
    ) -> tuple[Endpoint | None, str]:
        raise NotImplementedError

    def probe(
        self, config: RemoteLinkConfig, timeout: float
    ) -> ProbeResult:
        raise NotImplementedError

    def _tcp_failure(
        self,
        endpoint: Endpoint,
        timeout: float,
        manual_actions: tuple[str, ...] = (),
        details: Mapping[str, Any] | None = None,
    ) -> ProbeResult:
        checked = self.tcp_checker(endpoint.host, endpoint.port, timeout)
        return ProbeResult(
            provider=self.kind,
            available=True,
            healthy=checked.healthy,
            latency_ms=checked.latency_ms,
            reason_code=checked.reason_code,
            message=checked.message,
            details={
                "endpoint": endpoint.as_dict(),
                **dict(details or {}),
            },
            manual_actions=manual_actions,
            checked_at=time.time(),
        )


class DirectProvider(RemoteProvider):
    kind = PROVIDER_DIRECT

    def endpoint(
        self, config: RemoteLinkConfig, timeout: float
    ) -> tuple[Endpoint | None, str]:
        return resolve_endpoint(
            config.direct.ssh_alias,
            source=PROVIDER_DIRECT,
            runner=self.runner,
            timeout=timeout,
        )

    def probe(
        self, config: RemoteLinkConfig, timeout: float
    ) -> ProbeResult:
        if self.runner.which("ssh") is None:
            return ProbeResult(
                self.kind,
                False,
                False,
                None,
                "ssh_missing",
                "ssh command is not installed",
                manual_actions=("Install OpenSSH client and restore the r550 alias.",),
                checked_at=time.time(),
            )
        endpoint, warning = self.endpoint(config, timeout)
        if endpoint is None:
            return ProbeResult(
                self.kind,
                False,
                False,
                None,
                "direct_endpoint_missing",
                warning,
                checked_at=time.time(),
            )
        result = self._tcp_failure(endpoint, timeout)
        details = dict(result.details)
        details["warning"] = warning
        return ProbeResult(
            self.kind,
            True,
            result.healthy,
            result.latency_ms,
            result.reason_code,
            result.message,
            details=details,
            manual_actions=result.manual_actions,
            checked_at=result.checked_at,
        )


class TailscaleProvider(RemoteProvider):
    kind = PROVIDER_TAILSCALE

    def endpoint(
        self, config: RemoteLinkConfig, timeout: float
    ) -> tuple[Endpoint | None, str]:
        return _endpoint_from_config(
            config.tailscale,
            source=self.kind,
            runner=self.runner,
            timeout=timeout,
        )

    @staticmethod
    def _manual_actions() -> tuple[str, ...]:
        return (
            "Install Tailscale on both the VM and robot.",
            "Sign both devices into the same tailnet.",
            "Run `sudo tailscale up --ssh --accept-dns=false` manually on each device.",
            "Keep the existing r550 alias unchanged; use a separate configured SSH host.",
        )

    def probe(
        self, config: RemoteLinkConfig, timeout: float
    ) -> ProbeResult:
        cli = self.runner.which("tailscale")
        if cli is None:
            return ProbeResult(
                self.kind,
                False,
                False,
                None,
                "tailscale_missing",
                "Tailscale CLI is not installed",
                manual_actions=self._manual_actions(),
                checked_at=time.time(),
            )
        result = self.runner.run([cli, "status", "--json"], timeout)
        if result.timed_out:
            return ProbeResult(
                self.kind,
                True,
                False,
                None,
                "tailscale_status_timeout",
                "Tailscale status probe timed out",
                manual_actions=self._manual_actions(),
                checked_at=time.time(),
            )
        if result.returncode != 0:
            return ProbeResult(
                self.kind,
                True,
                False,
                None,
                "tailscale_not_ready",
                "Tailscale is not running or not logged in",
                manual_actions=self._manual_actions(),
                checked_at=time.time(),
            )
        try:
            status = _parse_json_output(result.stdout)
        except (TypeError, ValueError):
            return ProbeResult(
                self.kind,
                True,
                False,
                None,
                "tailscale_status_invalid",
                "Tailscale status output could not be parsed",
                manual_actions=self._manual_actions(),
                checked_at=time.time(),
            )
        if not isinstance(status, Mapping):
            return ProbeResult(
                self.kind,
                True,
                False,
                None,
                "tailscale_status_invalid",
                "Tailscale status output is not a JSON object",
                manual_actions=self._manual_actions(),
                checked_at=time.time(),
            )

        backend_state = str(status.get("BackendState", ""))
        self_data = status.get("Self")
        self_data = self_data if isinstance(self_data, Mapping) else {}
        self_online = bool(self_data.get("Online"))
        self_ips = self_data.get("TailscaleIPs")
        self_ips = [str(item) for item in self_ips] if isinstance(self_ips, list) else []
        expected_ip = config.tailscale.expected_ip
        expected_match = not expected_ip or expected_ip in self_ips
        details = {
            "backend_state": backend_state,
            "self_online": self_online,
            "expected_ip_match": expected_match,
        }
        if backend_state != "Running" or not self_online:
            return ProbeResult(
                self.kind,
                True,
                False,
                None,
                "tailscale_offline",
                "Tailscale backend is not online",
                details=details,
                manual_actions=self._manual_actions(),
                checked_at=time.time(),
            )
        if not expected_match:
            return ProbeResult(
                self.kind,
                True,
                False,
                None,
                "tailscale_identity_mismatch",
                "Tailscale address does not match expected_ip",
                details=details,
                manual_actions=self._manual_actions(),
                checked_at=time.time(),
            )

        endpoint, warning = self.endpoint(config, timeout)
        if endpoint is None:
            return ProbeResult(
                self.kind,
                True,
                False,
                None,
                "tailscale_endpoint_missing",
                warning,
                details=details,
                manual_actions=self._manual_actions(),
                checked_at=time.time(),
            )
        checked = self.tcp_checker(endpoint.host, endpoint.port, timeout)
        details["endpoint"] = endpoint.as_dict()
        details["warning"] = warning
        return ProbeResult(
            self.kind,
            True,
            checked.healthy,
            checked.latency_ms,
            checked.reason_code,
            checked.message,
            details=details,
            manual_actions=() if checked.healthy else self._manual_actions(),
            checked_at=time.time(),
        )


class ZeroTierProvider(RemoteProvider):
    kind = PROVIDER_ZEROTIER

    def endpoint(
        self, config: RemoteLinkConfig, timeout: float
    ) -> tuple[Endpoint | None, str]:
        return _endpoint_from_config(
            config.zerotier,
            source=self.kind,
            runner=self.runner,
            timeout=timeout,
        )

    @staticmethod
    def _manual_actions() -> tuple[str, ...]:
        return (
            "Install ZeroTier One on both the VM and robot.",
            "Join the same ZeroTier network and authorize both members manually.",
            "Use a separate SSH host for ZeroTier; do not overwrite the r550 alias.",
        )

    def _read_info(self, cli: str, timeout: float) -> Mapping[str, Any] | None:
        candidates = ([cli, "-j", "info"], [cli, "info", "-j"])
        for command in candidates:
            result = self.runner.run(command, timeout)
            if result.returncode != 0 or result.timed_out:
                continue
            try:
                parsed = _parse_json_output(result.stdout)
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, Mapping):
                return parsed
        return None

    def _network_ok(self, cli: str, network_id: str, timeout: float) -> bool:
        candidates = (
            [cli, "listnetworks", "-j"],
            [cli, "-j", "listnetworks"],
        )
        for command in candidates:
            result = self.runner.run(command, timeout)
            if result.returncode != 0 or result.timed_out:
                continue
            try:
                parsed = _parse_json_output(result.stdout)
            except (TypeError, ValueError):
                continue
            if not isinstance(parsed, list):
                continue
            for network in parsed:
                if not isinstance(network, Mapping):
                    continue
                if str(network.get("id", "")).lower() != network_id.lower():
                    continue
                return str(network.get("status", "")).upper() == "OK"
        return False

    def probe(
        self, config: RemoteLinkConfig, timeout: float
    ) -> ProbeResult:
        cli = self.runner.which("zerotier-cli")
        if cli is None:
            return ProbeResult(
                self.kind,
                False,
                False,
                None,
                "zerotier_missing",
                "ZeroTier CLI is not installed",
                manual_actions=self._manual_actions(),
                checked_at=time.time(),
            )
        info = self._read_info(cli, timeout)
        if info is None:
            return ProbeResult(
                self.kind,
                True,
                False,
                None,
                "zerotier_not_ready",
                "ZeroTier service is not running or not authorized",
                manual_actions=self._manual_actions(),
                checked_at=time.time(),
            )
        online_value = info.get("online")
        online = online_value is True or str(online_value).lower() == "true"
        details: dict[str, Any] = {"service_online": online}
        if not online:
            return ProbeResult(
                self.kind,
                True,
                False,
                None,
                "zerotier_offline",
                "ZeroTier service is offline",
                details=details,
                manual_actions=self._manual_actions(),
                checked_at=time.time(),
            )
        network_id = config.zerotier.network_id
        if network_id:
            network_ok = self._network_ok(cli, network_id, timeout)
            details["network_ok"] = network_ok
            if not network_ok:
                return ProbeResult(
                    self.kind,
                    True,
                    False,
                    None,
                    "zerotier_network_not_ok",
                    "Configured ZeroTier network is not OK",
                    details=details,
                    manual_actions=self._manual_actions(),
                    checked_at=time.time(),
                )

        endpoint, warning = self.endpoint(config, timeout)
        if endpoint is None:
            return ProbeResult(
                self.kind,
                True,
                False,
                None,
                "zerotier_endpoint_missing",
                warning,
                details=details,
                manual_actions=self._manual_actions(),
                checked_at=time.time(),
            )
        checked = self.tcp_checker(endpoint.host, endpoint.port, timeout)
        details["endpoint"] = endpoint.as_dict()
        details["warning"] = warning
        expected_ip = config.zerotier.expected_ip
        expected_match = not expected_ip or endpoint.host == expected_ip
        details["expected_ip_match"] = expected_match
        if not expected_match:
            return ProbeResult(
                self.kind,
                True,
                False,
                checked.latency_ms,
                "zerotier_identity_mismatch",
                "Resolved ZeroTier endpoint does not match expected_ip",
                details=details,
                manual_actions=self._manual_actions(),
                checked_at=time.time(),
            )
        return ProbeResult(
            self.kind,
            True,
            checked.healthy,
            checked.latency_ms,
            checked.reason_code,
            checked.message,
            details=details,
            manual_actions=() if checked.healthy else self._manual_actions(),
            checked_at=time.time(),
        )


class ReverseTunnelProvider(RemoteProvider):
    kind = PROVIDER_REVERSE_TUNNEL

    def endpoint(
        self, config: RemoteLinkConfig, _timeout: float
    ) -> tuple[Endpoint | None, str]:
        tunnel = config.reverse_tunnel
        if not tunnel.local_host:
            return None, "reverse tunnel local host is not configured"
        target = _target_with_user(tunnel.local_host, tunnel.ssh_user)
        return (
            Endpoint(
                target,
                tunnel.local_host,
                tunnel.local_port,
                tunnel.ssh_user,
                self.kind,
            ),
            "",
        )

    @staticmethod
    def _manual_actions(config: RemoteLinkConfig) -> tuple[str, ...]:
        tunnel = config.reverse_tunnel
        if not tunnel.relay_host or not tunnel.remote_port:
            return (
                "Configure relay_host and remote_port with a public SSH relay.",
                "Provide relay SSH credentials outside this config via an SSH key or agent.",
            )
        relay_target = _target_with_user(tunnel.relay_host, tunnel.relay_user)
        return (
            "Manually start the reverse tunnel on the robot when needed:",
            (
                f"ssh -N -T -R {tunnel.remote_port}:localhost:22 "
                f"{relay_target}"
            ),
            "Then use the VM-side local_host:local_port endpoint.",
            "This workbench does not launch or keep that tunnel alive automatically.",
        )

    def probe(
        self, config: RemoteLinkConfig, timeout: float
    ) -> ProbeResult:
        tunnel = config.reverse_tunnel
        manual = self._manual_actions(config)
        if not tunnel.relay_host or not tunnel.remote_port:
            return ProbeResult(
                self.kind,
                False,
                False,
                None,
                "reverse_tunnel_not_configured",
                "Reverse tunnel relay is not configured",
                manual_actions=manual,
                checked_at=time.time(),
            )
        endpoint, warning = self.endpoint(config, timeout)
        if endpoint is None:
            return ProbeResult(
                self.kind,
                True,
                False,
                None,
                "reverse_tunnel_endpoint_missing",
                warning,
                manual_actions=manual,
                checked_at=time.time(),
            )
        checked = self.tcp_checker(endpoint.host, endpoint.port, timeout)
        return ProbeResult(
            self.kind,
            True,
            checked.healthy,
            checked.latency_ms,
            checked.reason_code,
            checked.message,
            details={"endpoint": endpoint.as_dict()},
            manual_actions=() if checked.healthy else manual,
            checked_at=time.time(),
        )


class RemoteLinkManager:
    """Read-only provider selection with an always-safe direct fallback."""

    def __init__(
        self,
        config_path: Path | str | None = None,
        *,
        runner: CommandRunner | None = None,
        tcp_checker: Callable[[str, int, float], TcpProbeResult] | None = None,
    ) -> None:
        self.config_path = (
            Path(config_path).expanduser()
            if config_path is not None
            else DEFAULT_CONFIG_PATH
        )
        loaded = load_config_diagnostics(self.config_path)
        self.config = loaded.config
        self.config_errors = list(loaded.errors)
        self.runner = runner or CommandRunner()
        self.tcp_checker = tcp_checker or tcp_probe
        self._providers: dict[str, RemoteProvider] = {
            PROVIDER_DIRECT: DirectProvider(self.runner, self.tcp_checker),
            PROVIDER_TAILSCALE: TailscaleProvider(
                self.runner, self.tcp_checker
            ),
            PROVIDER_ZEROTIER: ZeroTierProvider(self.runner, self.tcp_checker),
            PROVIDER_REVERSE_TUNNEL: ReverseTunnelProvider(
                self.runner, self.tcp_checker
            ),
        }
        self._lock = RLock()
        self._remote_active = False
        self._probe_cache: dict[str, tuple[float, ProbeResult]] = {}
        self._last_direct_probe: ProbeResult | None = None

    def _provider(self, kind: str) -> RemoteProvider:
        return self._providers.get(kind, self._providers[PROVIDER_DIRECT])

    def _probe(
        self, kind: str, *, force: bool = False
    ) -> ProbeResult:
        now = time.monotonic()
        cached = self._probe_cache.get(kind)
        if (
            not force
            and cached is not None
            and now - cached[0] <= self.config.health_ttl_s
        ):
            return cached[1]
        started = time.perf_counter()
        try:
            result = self._provider(kind).probe(
                self.config, self.config.probe_timeout_s
            )
        except Exception as exc:
            result = ProbeResult(
                provider=kind,
                available=False,
                healthy=False,
                latency_ms=None,
                reason_code="probe_exception",
                message=f"provider probe failed safely: {exc}",
                manual_actions=("Remote enhancement was not applied; direct SSH remains active.",),
                checked_at=time.time(),
            )
        if result.latency_ms is None:
            result = ProbeResult(
                provider=result.provider,
                available=result.available,
                healthy=result.healthy,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                reason_code=result.reason_code,
                message=result.message,
                details=result.details,
                manual_actions=result.manual_actions,
                checked_at=result.checked_at or time.time(),
            )
        self._probe_cache[kind] = (time.monotonic(), result)
        if kind == PROVIDER_DIRECT:
            self._last_direct_probe = result
        return result

    def _base_status(self) -> dict[str, Any]:
        remote_requested = (
            self.config.enabled
            and self.config.provider not in (PROVIDER_DIRECT, "")
        )
        return {
            "schema_version": CONFIG_VERSION,
            "config_path": str(self.config_path),
            "enabled": self.config.enabled,
            "configured_provider": self.config.provider,
            "fallback_provider": PROVIDER_DIRECT,
            "remote_requested": remote_requested,
            "remote_active": False,
            "fallback_active": remote_requested,
            "active_provider": PROVIDER_DIRECT,
            "effective_provider": PROVIDER_DIRECT,
            "state": STATE_OFF,
            "reason_code": "remote_disabled",
            "message": "Remote enhancement disabled; hotspot direct SSH is active.",
            "latency_ms": None,
            "ssh_target": self.config.direct.ssh_alias,
            "camera_target": self.config.direct.camera_alias,
            "ssh_port": None,
            "ssh_user": "",
            "ssh_options": [],
            "manual_actions": [],
            "config_errors": list(self.config_errors),
            "probe": None,
        }

    def get_status(self, *, force_probe: bool = False) -> dict[str, Any]:
        """Return endpoint selection, health, and fallback state.

        This method is safe to call from the UI status poller. It never raises
        because a remote provider is missing or unhealthy.
        """
        try:
            with self._lock:
                status = self._base_status()
                if not self.config.enabled:
                    return status

                if self.config.provider == PROVIDER_DIRECT:
                    direct_probe = self._last_direct_probe
                    if direct_probe is not None:
                        status.update(
                            {
                                "state": (
                                    STATE_GOOD
                                    if direct_probe.healthy
                                    else STATE_WARN
                                ),
                                "reason_code": direct_probe.reason_code,
                                "message": direct_probe.message,
                                "latency_ms": direct_probe.latency_ms,
                                "probe": direct_probe.as_dict(),
                            }
                        )
                    return status

                requested = self.config.provider
                if not self._remote_active:
                    cached = self._probe_cache.get(requested)
                    if cached is None:
                        status.update(
                            {
                                "state": STATE_WARN,
                                "reason_code": "remote_not_started",
                                "message": (
                                    "Remote enhancement is configured but not "
                                    "selected; direct SSH remains active."
                                ),
                                "fallback_active": True,
                            }
                        )
                        return status
                    probe = cached[1]
                    status.update(
                        {
                            "state": STATE_WARN,
                            "reason_code": probe.reason_code,
                            "message": (
                                "Remote provider is unavailable; direct SSH "
                                f"remains active: {probe.message}"
                            ),
                            "fallback_active": True,
                            "latency_ms": probe.latency_ms,
                            "manual_actions": list(probe.manual_actions),
                            "probe": probe.as_dict(),
                        }
                    )
                    return status

                probe = self._probe(requested, force=force_probe)
                status["probe"] = probe.as_dict()
                status["latency_ms"] = probe.latency_ms
                if not probe.healthy:
                    self._remote_active = False
                    status.update(
                        {
                            "state": STATE_WARN,
                            "reason_code": probe.reason_code,
                            "message": (
                                f"Remote provider failed; falling back to "
                                f"direct SSH: {probe.message}"
                            ),
                            "fallback_active": True,
                            "manual_actions": list(probe.manual_actions),
                        }
                    )
                    return status

                endpoint = self._provider(requested).endpoint(
                    self.config, self.config.probe_timeout_s
                )[0]
                if endpoint is None:
                    self._remote_active = False
                    status.update(
                        {
                            "state": STATE_WARN,
                            "reason_code": "remote_endpoint_missing",
                            "message": (
                                "Remote endpoint could not be resolved; "
                                "direct SSH remains active."
                            ),
                            "fallback_active": True,
                        }
                    )
                    return status
                status.update(
                    {
                        "remote_active": True,
                        "fallback_active": False,
                        "active_provider": requested,
                        "effective_provider": requested,
                        "state": STATE_GOOD,
                        "reason_code": "remote_healthy",
                        "message": f"Remote provider {requested} is healthy.",
                        "ssh_target": endpoint.target,
                        "camera_target": endpoint.target,
                        "ssh_port": endpoint.port,
                        "ssh_user": endpoint.user,
                        "ssh_options": (
                            ["-p", str(endpoint.port)]
                            if (
                                requested == PROVIDER_REVERSE_TUNNEL
                                and endpoint.port != 22
                            )
                            else []
                        ),
                        "manual_actions": [],
                    }
                )
                return status
        except Exception as exc:
            fallback = self._base_status()
            fallback.update(
                {
                    "state": STATE_WARN,
                    "reason_code": "manager_failure_fallback",
                    "message": (
                        "Remote manager failed safely; hotspot direct SSH "
                        f"remains active: {exc}"
                    ),
                    "fallback_active": True,
                }
            )
            return fallback

    def start_provider(self) -> dict[str, Any]:
        """Select a healthy remote path, otherwise keep the direct alias.

        This does not start Tailscale, ZeroTier, sshd, or a tunnel process.
        """
        try:
            with self._lock:
                if not self.config.enabled:
                    self._remote_active = False
                    return self.get_status()
                if self.config.provider == PROVIDER_DIRECT:
                    self._last_direct_probe = self._probe(
                        PROVIDER_DIRECT, force=True
                    )
                    self._remote_active = False
                    return self.get_status()
                probe = self._probe(self.config.provider, force=True)
                self._remote_active = bool(probe.healthy)
                return self.get_status()
        except Exception as exc:
            self._remote_active = False
            status = self._base_status()
            status.update(
                {
                    "state": STATE_WARN,
                    "reason_code": "start_failed_fallback",
                    "message": (
                        "Could not enable remote provider; direct SSH remains "
                        f"active: {exc}"
                    ),
                    "fallback_active": True,
                }
            )
            return status

    def stop_provider(self) -> dict[str, Any]:
        """Detach from the remote provider without stopping system services."""
        with self._lock:
            self._remote_active = False
            self._probe_cache.clear()
            self._last_direct_probe = None
            return self.get_status()

    def cleanup(self) -> dict[str, Any]:
        return self.stop_provider()

    def ssh_target(self) -> str:
        try:
            return str(self.get_status().get("ssh_target") or self.config.direct.ssh_alias)
        except Exception:
            return self.config.direct.ssh_alias

    def camera_target(self) -> str:
        try:
            return str(
                self.get_status().get("camera_target")
                or self.config.direct.camera_alias
            )
        except Exception:
            return self.config.direct.camera_alias

    def ssh_options(self) -> list[str]:
        """Return additional SSH arguments for the effective endpoint."""
        try:
            options = self.get_status().get("ssh_options", [])
            return [str(item) for item in options] if isinstance(options, list) else []
        except Exception:
            return []

    def diagnose(self, *, include_all: bool = False) -> dict[str, Any]:
        with self._lock:
            requested = self.config.provider
            kinds = [requested] if requested else [PROVIDER_DIRECT]
            if PROVIDER_DIRECT not in kinds:
                kinds.append(PROVIDER_DIRECT)
            if include_all:
                kinds = list(PROVIDERS)
            results: dict[str, Any] = {}
            for kind in kinds:
                results[kind] = self._probe(kind, force=True).as_dict()
            return {
                "manager": self.get_status(force_probe=True),
                "config_path": str(self.config_path),
                "config_errors": list(self.config_errors),
                "providers": results,
                "notes": [
                    "All probes are read-only.",
                    "No route, DNS, SSH alias, or firewall configuration is changed.",
                    "No overlay daemon or tunnel process is started.",
                ],
            }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="R550 optional remote-link diagnostics"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="remote link JSON configuration",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    status = subparsers.add_parser(
        "status", help="show the effective SSH target and fallback state"
    )
    status.add_argument("--force-probe", action="store_true")

    diagnose = subparsers.add_parser(
        "diagnose", help="run read-only provider diagnostics"
    )
    diagnose.add_argument(
        "--all",
        action="store_true",
        help="probe direct, Tailscale, ZeroTier, and reverse tunnel providers",
    )

    example = subparsers.add_parser(
        "write-example", help="write a disabled Tailscale example config"
    )
    example.add_argument("--output", type=Path, default=DEFAULT_CONFIG_PATH)
    example.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "write-example":
        try:
            path = write_example_config(args.output, overwrite=args.overwrite)
        except (OSError, RemoteLinkConfigError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
            return 1
        print(json.dumps({"ok": True, "path": str(path)}, ensure_ascii=False))
        return 0

    manager = RemoteLinkManager(args.config)
    if args.command == "status":
        payload = manager.get_status(force_probe=args.force_probe)
    else:
        payload = manager.diagnose(include_all=args.all)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
