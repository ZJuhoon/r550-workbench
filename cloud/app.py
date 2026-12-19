#!/usr/bin/env python3
"""Secure web gateway for the R550 workbench."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("ROBOCUP_DATA_DIR", APP_DIR / "data"))
STATE_FILE = DATA_DIR / "state.json"
AUDIT_FILE = DATA_DIR / "audit.jsonl"
STATIC_DIR = APP_DIR / "static"
SESSION_COOKIE = "robocup_session"
SESSION_TTL_S = 8 * 60 * 60
MAX_QUEUE = 50
ALLOWED_ACTIONS = {
    "initial_pose",
    "ready",
    "short",
    "go",
    "exit",
    "exit_auto",
    "start_vision",
    "start_nav",
    "navigate",
    "search",
    "cruise",
    "stop",
    "status",
}


class CommandRequest(BaseModel):
    action: str
    text: str = Field(default="", max_length=160)
    include_exit: bool = True


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=256)


class BridgeAck(BaseModel):
    command_id: str = Field(min_length=1, max_length=100)
    ok: bool
    status: Literal["ok", "blocked", "error", "timeout"]
    detail: str = Field(default="", max_length=2000)
    snapshot: dict[str, Any] | None = None


class BridgeStatus(BaseModel):
    connected: bool
    detail: str = Field(default="", max_length=1000)
    snapshot: dict[str, Any] | None = None


def _session_secret() -> bytes:
    value = os.environ.get("ROBOCUP_SESSION_SECRET", "")
    if len(value) < 32:
        raise RuntimeError("ROBOCUP_SESSION_SECRET must contain at least 32 characters")
    return value.encode("utf-8")


def _bridge_token() -> str:
    value = os.environ.get("ROBOCUP_BRIDGE_TOKEN", "")
    if len(value) < 32:
        raise RuntimeError("ROBOCUP_BRIDGE_TOKEN must contain at least 32 characters")
    return value


def _admin_user() -> str:
    return os.environ.get("ROBOCUP_ADMIN_USER", "admin")


def _admin_password_hash() -> str:
    value = os.environ.get("ROBOCUP_ADMIN_PASSWORD_HASH", "")
    if not value.startswith("pbkdf2_sha256$"):
        raise RuntimeError("ROBOCUP_ADMIN_PASSWORD_HASH is missing or invalid")
    return value


def make_password_hash(password: str, *, iterations: int = 310_000) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return "pbkdf2_sha256${}${}${}".format(
        iterations,
        base64.urlsafe_b64encode(salt).decode().rstrip("="),
        base64.urlsafe_b64encode(digest).decode().rstrip("="),
    )


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations_text, salt_text, digest_text = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iterations_text)
        salt = base64.urlsafe_b64decode(salt_text + "=" * (-len(salt_text) % 4))
        expected = base64.urlsafe_b64decode(digest_text + "=" * (-len(digest_text) % 4))
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def create_session(username: str, now: float | None = None) -> str:
    issued = int(time.time() if now is None else now)
    payload = f"{username}|{issued + SESSION_TTL_S}"
    signature = hmac.new(
        _session_secret(),
        payload.encode(),
        hashlib.sha256,
    ).hexdigest()
    return f"{payload}|{signature}"


def verify_session(value: str) -> str | None:
    try:
        username, expires_text, signature = value.rsplit("|", 2)
        payload = f"{username}|{expires_text}"
        expected = hmac.new(
            _session_secret(),
            payload.encode(),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return None
        if int(expires_text) < int(time.time()):
            return None
        return username
    except (ValueError, TypeError):
        return None


def csrf_token(session_value: str) -> str:
    return hmac.new(
        _session_secret(),
        b"csrf|" + session_value.encode(),
        hashlib.sha256,
    ).hexdigest()


class StateStore:
    def __init__(self, path: Path, audit_path: Path) -> None:
        self.path = path
        self.audit_path = audit_path
        self.lock = threading.RLock()
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            self._write(
                {
                    "version": 1,
                    "bridge": {
                        "connected": False,
                        "last_seen_unix": 0,
                        "detail": "未连接",
                        "snapshot": None,
                    },
                    "commands": [],
                    "audit_tail": [],
                }
            )

    def _read(self) -> dict[str, Any]:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                return value
        except (OSError, ValueError):
            pass
        return {
            "version": 1,
            "bridge": {
                "connected": False,
                "last_seen_unix": 0,
                "detail": "状态文件不可读",
                "snapshot": None,
            },
            "commands": [],
            "audit_tail": [],
        }

    def _write(self, state: dict[str, Any]) -> None:
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            state = self._read()
            bridge = state.setdefault("bridge", {})
            last_seen = float(bridge.get("last_seen_unix", 0) or 0)
            bridge["connected"] = bool(
                bridge.get("connected") and time.time() - last_seen <= 12
            )
            return state

    def audit(self, actor: str, action: str, detail: str = "") -> None:
        item = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "unix": round(time.time(), 3),
            "actor": actor,
            "action": action,
            "detail": detail[:2000],
        }
        line = json.dumps(item, ensure_ascii=False)
        with self.lock:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            state = self._read()
            tail = list(state.get("audit_tail", []))
            tail.append(item)
            state["audit_tail"] = tail[-50:]
            self._write(state)

    def enqueue(self, action: str, text: str, include_exit: bool, actor: str) -> dict[str, Any]:
        if action not in ALLOWED_ACTIONS:
            raise ValueError("unsupported action")
        if action in {"navigate", "search"} and not text.strip():
            raise ValueError(f"{action} requires text")
        if action not in {"navigate", "search"} and text:
            raise ValueError(f"{action} does not accept text")
        with self.lock:
            state = self._read()
            pending = [
                item for item in state.get("commands", [])
                if item.get("status") in {"pending", "delivered"}
            ]
            if len(pending) >= MAX_QUEUE:
                raise ValueError("command queue is full")
            command = {
                "id": secrets.token_hex(12),
                "action": action,
                "text": text.strip(),
                "include_exit": bool(include_exit),
                "created_unix": round(time.time(), 3),
                "created_by": actor,
                "status": "pending",
            }
            commands = list(state.get("commands", []))
            commands.append(command)
            state["commands"] = commands[-250:]
            self._write(state)
        self.audit(actor, "enqueue:" + action, text)
        return command

    def next_command(self) -> dict[str, Any] | None:
        with self.lock:
            state = self._read()
            for command in state.get("commands", []):
                if command.get("status") == "pending":
                    command["status"] = "delivered"
                    command["delivered_unix"] = round(time.time(), 3)
                    self._write(state)
                    return dict(command)
        return None

    def ack(self, ack: BridgeAck) -> bool:
        with self.lock:
            state = self._read()
            for command in state.get("commands", []):
                if command.get("id") == ack.command_id:
                    command.update(
                        status=ack.status,
                        ok=ack.ok,
                        detail=ack.detail,
                        completed_unix=round(time.time(), 3),
                        snapshot=ack.snapshot,
                    )
                    self._write(state)
                    return True
        return False

    def bridge_status(self, status: BridgeStatus) -> None:
        with self.lock:
            state = self._read()
            state["bridge"] = {
                "connected": status.connected,
                "last_seen_unix": round(time.time(), 3),
                "detail": status.detail,
                "snapshot": status.snapshot,
            }
            self._write(state)


STORE = StateStore(STATE_FILE, AUDIT_FILE)
app = FastAPI(
    title="R550 Remote Workbench",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _require_user(request: Request) -> tuple[str, str]:
    cookie = request.cookies.get(SESSION_COOKIE, "")
    username = verify_session(cookie)
    if username is None:
        raise HTTPException(status_code=401, detail="login required")
    return username, cookie


def _require_csrf(request: Request, token: str | None) -> None:
    _, cookie = _require_user(request)
    expected = csrf_token(cookie)
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=403, detail="invalid CSRF token")
    origin = request.headers.get("origin", "")
    if origin:
        allowed_hosts = {
            value.strip()
            for value in os.environ.get(
                "ROBOCUP_ALLOWED_ORIGINS",
                "https://example.com",
            ).split(",")
            if value.strip()
        }
        if origin.rstrip("/") not in allowed_hosts:
            raise HTTPException(status_code=403, detail="origin rejected")


def _require_bridge(authorization: str | None) -> None:
    expected = "Bearer " + _bridge_token()
    if not authorization or not hmac.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="bridge authentication failed")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self' 'unsafe-inline'; connect-src 'self'; object-src 'none'; "
        "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/health")
@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "service": "r550-robocup-gateway",
        "time": round(time.time(), 3),
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/login")
def login(payload: LoginRequest, response: Response, request: Request):
    supplied = payload.username.strip()
    valid_user = hmac.compare_digest(supplied, _admin_user())
    valid_password = verify_password(payload.password, _admin_password_hash())
    client = request.client.host if request.client else "unknown"
    if not valid_user or not valid_password:
        STORE.audit(client, "login_failed", supplied[:80])
        raise HTTPException(status_code=401, detail="invalid credentials")
    session = create_session(supplied)
    response.set_cookie(
        SESSION_COOKIE,
        session,
        max_age=SESSION_TTL_S,
        httponly=True,
        secure=os.environ.get("ROBOCUP_COOKIE_SECURE", "1") != "0",
        samesite="strict",
        path="/robocup",
    )
    STORE.audit(supplied, "login")
    return {"ok": True, "csrf": csrf_token(session)}


@app.post("/api/logout")
def logout(
    request: Request,
    response: Response,
    x_csrf_token: str | None = Header(default=None),
):
    _require_csrf(request, x_csrf_token)
    username, _ = _require_user(request)
    response.delete_cookie(SESSION_COOKIE, path="/robocup")
    STORE.audit(username, "logout")
    return {"ok": True}


@app.get("/api/status")
def status(request: Request):
    username, cookie = _require_user(request)
    state = STORE.snapshot()
    return {
        "ok": True,
        "user": username,
        "csrf": csrf_token(cookie),
        "bridge": state.get("bridge", {}),
        "commands": list(reversed(state.get("commands", [])[-20:])),
        "audit": list(reversed(state.get("audit_tail", [])[-20:])),
    }


@app.post("/api/command")
def command(
    payload: CommandRequest,
    request: Request,
    x_csrf_token: str | None = Header(default=None),
):
    _require_csrf(request, x_csrf_token)
    username, _ = _require_user(request)
    action = payload.action.strip().lower()
    try:
        item = STORE.enqueue(
            action,
            payload.text,
            payload.include_exit,
            username,
        )
    except ValueError as exc:
        STORE.audit(username, "command_rejected", f"{action}: {exc}")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "command": item}


@app.get("/api/bridge/poll")
def bridge_poll(
    authorization: str | None = Header(default=None),
):
    _require_bridge(authorization)
    STORE.bridge_status(BridgeStatus(connected=True, detail="在线"))
    return {"ok": True, "command": STORE.next_command()}


@app.post("/api/bridge/heartbeat")
def bridge_heartbeat(
    payload: BridgeStatus,
    authorization: str | None = Header(default=None),
):
    _require_bridge(authorization)
    STORE.bridge_status(payload)
    return {"ok": True, "time": round(time.time(), 3)}


@app.post("/api/bridge/ack")
def bridge_ack(
    payload: BridgeAck,
    authorization: str | None = Header(default=None),
):
    _require_bridge(authorization)
    if not STORE.ack(payload):
        raise HTTPException(status_code=404, detail="unknown command")
    STORE.audit("bridge", "ack:" + payload.status, payload.detail)
    return {"ok": True}


@app.exception_handler(RuntimeError)
async def runtime_error(_request: Request, exc: RuntimeError):
    return JSONResponse(
        status_code=503,
        content={"ok": False, "detail": str(exc)},
    )
