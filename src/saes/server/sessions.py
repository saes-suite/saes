"""Anonymous HMAC-signed session middleware, TTL cleanup, and IP rate limiting.

This module provides a single unified request-context mechanism reused by both
``saes`` and ``saes-ai``:

- When ``SAES_MULTIUSER_MODE=false`` (default), requests run trivially in the
  single default workspace with no session cookie overhead.
- When ``SAES_MULTIUSER_MODE=true``, requests carry an ``HttpOnly`` HMAC-signed
  UUIDv4 session cookie shared across ``saes`` and ``saes-ai`` under the same
  origin, partitioning storage safely per session.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import re
import shutil
import time
import uuid
from collections import deque
from contextvars import ContextVar, Token
from pathlib import Path

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from saes.server.config import get_server_config

logger = logging.getLogger("saes.server.sessions")

UUID4_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
HEX_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
LAST_ACCESS_FILE = ".last_access"
_TOUCH_THROTTLE_SECONDS = 60.0

_current_session_id: ContextVar[str | None] = ContextVar("saes_session_id", default=None)


def generate_session_id() -> str:
    """Generate a lowercase canonical UUIDv4 session identifier."""
    return str(uuid.uuid4())


def validate_session_id(session_id: str | None) -> str:
    """Strictly validate that ``session_id`` is a canonical lowercase UUIDv4.

    Raises:
        ValueError: If the identifier is empty or does not strictly match UUIDv4.
    """
    if not session_id or not isinstance(session_id, str) or not UUID4_RE.fullmatch(session_id):
        raise ValueError("Invalid session identifier format.")
    return session_id


def sign_session_id(session_id: str, secret: str) -> str:
    """Sign a validated UUIDv4 session ID with HMAC-SHA256."""
    sid = validate_session_id(session_id)
    if not secret:
        raise ValueError("Session signing secret must be non-empty.")
    sig = hmac.new(secret.encode("utf-8"), sid.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{sid}.{sig}"


def verify_session_token(token: str | None, secret: str) -> str | None:
    """Verify a signed session cookie value and return the UUIDv4 or ``None``."""
    if not token or not secret:
        return None
    parts = token.split(".")
    if len(parts) != 2:
        return None
    sid, sig = parts
    if not UUID4_RE.fullmatch(sid) or not HEX_DIGEST_RE.fullmatch(sig):
        return None
    expected = hmac.new(secret.encode("utf-8"), sid.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    return sid


def get_current_session_id() -> str | None:
    """Return the active request's validated session ID, or ``None`` in single-user mode."""
    return _current_session_id.get()


def set_current_session_id(session_id: str | None) -> Token[str | None]:
    """Bind a session ID to the current async/thread execution context."""
    if session_id is not None:
        validate_session_id(session_id)
    return _current_session_id.set(session_id)


def reset_current_session_id(token: Token[str | None]) -> None:
    """Restore the previous session context token."""
    _current_session_id.reset(token)


def get_base_datasets_dir() -> Path:
    """Return the root datasets directory (without session partitioning)."""
    custom_dir = os.getenv("SAES_DATASETS_DIR")
    if custom_dir:
        return Path(custom_dir).resolve()
    return (Path(__file__).resolve().parents[3] / "datasets").resolve()


def get_sessions_root(base_dir: Path | None = None) -> Path:
    """Return the parent directory that stores partitioned per-session workspaces."""
    root = base_dir.resolve() if base_dir is not None else get_base_datasets_dir()
    return (root / "sessions").resolve()


def resolve_session_dir(session_id: str, base_dir: Path | None = None) -> Path:
    """Resolve and verify the isolated workspace path for a validated UUIDv4 session."""
    sid = validate_session_id(session_id)
    sessions_root = get_sessions_root(base_dir)
    target = (sessions_root / sid).resolve()
    if not target.is_relative_to(sessions_root) or target == sessions_root:
        raise ValueError("Session path escapes sessions root.")
    return target


def touch_session_activity(session_dir: Path, *, force: bool = False) -> None:
    """Update the ``.last_access`` marker for an existing session directory."""
    if not session_dir.is_dir():
        return
    marker = session_dir / LAST_ACCESS_FILE
    now = time.time()
    if not force and marker.is_file():
        try:
            if (now - marker.stat().st_mtime) < _TOUCH_THROTTLE_SECONDS:
                return
        except OSError:
            pass
    try:
        marker.touch(exist_ok=True)
        os.utime(marker, (now, now))
    except OSError:
        logger.debug("Could not update last_access marker for %s", session_dir)


def _session_last_activity(session_dir: Path) -> float:
    marker = session_dir / LAST_ACCESS_FILE
    if marker.is_file():
        try:
            return marker.stat().st_mtime
        except OSError:
            pass
    latest = 0.0
    try:
        latest = session_dir.stat().st_mtime
        for child in session_dir.iterdir():
            try:
                latest = max(latest, child.stat().st_mtime)
            except OSError:
                continue
    except OSError:
        return latest
    return latest


def cleanup_expired_sessions(
    base_dir: Path | None = None,
    ttl_hours: float | None = None,
    now: float | None = None,
) -> int:
    """Delete inactive session directories older than ``ttl_hours``.

    Only directories whose name strictly matches canonical UUIDv4 inside
    ``<base_dir>/sessions`` are eligible for deletion.
    """
    cfg = get_server_config()
    effective_ttl = cfg.session_ttl_hours if ttl_hours is None else ttl_hours
    if effective_ttl <= 0:
        return 0

    sessions_root = get_sessions_root(base_dir)
    if not sessions_root.is_dir():
        return 0

    cutoff = (time.time() if now is None else now) - (effective_ttl * 3600.0)
    removed = 0
    for entry in list(sessions_root.iterdir()):
        if not entry.is_dir() or entry.is_symlink():
            continue
        if not UUID4_RE.fullmatch(entry.name):
            continue
        resolved = entry.resolve()
        if not resolved.is_relative_to(sessions_root) or resolved == sessions_root:
            continue
        last_seen = _session_last_activity(resolved)
        if last_seen <= cutoff:
            shutil.rmtree(resolved, ignore_errors=True)
            removed += 1
    if removed:
        logger.info("Cleaned up %d expired SAES session workspace(s).", removed)
    return removed


async def session_cleanup_loop(stop_event: asyncio.Event) -> None:
    """Background asyncio loop that periodically purges expired sessions."""
    while not stop_event.is_set():
        cfg = get_server_config()
        if cfg.multiuser_mode:
            try:
                await asyncio.to_thread(cleanup_expired_sessions)
            except Exception:
                logger.exception("Error while running expired session cleanup.")
        interval_seconds = max(5.0, cfg.cleanup_interval_minutes * 60.0)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
        except TimeoutError:
            continue


class SessionMiddleware(BaseHTTPMiddleware):
    """Attach a validated HMAC-signed session ID to requests in multi-user mode.

    In single-user mode (``SAES_MULTIUSER_MODE=false``), this middleware is a
    zero-overhead no-op.
    """

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        cfg = get_server_config()
        if not cfg.multiuser_mode:
            return await call_next(request)

        secret = cfg.require_session_secret()
        raw_cookie = request.cookies.get(cfg.cookie_name)
        session_id = verify_session_token(raw_cookie, secret)
        is_new_cookie = session_id is None
        if session_id is None:
            session_id = generate_session_id()

        token = set_current_session_id(session_id)
        try:
            # Refresh TTL only if the session workspace already exists on disk.
            session_dir = resolve_session_dir(session_id)
            if session_dir.is_dir():
                touch_session_activity(session_dir)
            response = await call_next(request)
        finally:
            reset_current_session_id(token)

        if is_new_cookie:
            signed = sign_session_id(session_id, secret)
            response.set_cookie(
                key=cfg.cookie_name,
                value=signed,
                max_age=cfg.cookie_max_age_seconds,
                path="/",
                httponly=True,
                secure=cfg.cookie_secure,
                samesite=cfg.cookie_samesite,
            )
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Lightweight sliding-window per-IP rate limiter governed by env var.

    Disabled (zero overhead) when the configured RPM is ``<= 0``.
    """

    def __init__(self, app: object, rpm_env_var: str = "SAES_RATE_LIMIT_RPM") -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._rpm_env_var = rpm_env_var
        self._hits: dict[str, deque[float]] = {}
        self._last_prune: float = 0.0

    def _current_rpm(self) -> int:
        raw = os.getenv(self._rpm_env_var)
        if raw and raw.strip():
            try:
                val = int(raw.strip())
                return max(0, val)
            except ValueError:
                return 0
        return get_server_config().rate_limit_rpm

    def _client_ip(self, request: Request) -> str:
        cfg = get_server_config()
        if cfg.trust_proxy_headers:
            forwarded = request.headers.get("x-forwarded-for")
            if forwarded:
                first = forwarded.split(",")[0].strip()
                if first:
                    return first
            real_ip = request.headers.get("x-real-ip")
            if real_ip and real_ip.strip():
                return real_ip.strip()
        return request.client.host if request.client else "unknown"

    def _prune(self, now: float) -> None:
        if (now - self._last_prune) < 60.0:
            return
        self._last_prune = now
        cutoff = now - 60.0
        stale_keys = [ip for ip, q in self._hits.items() if not q or q[-1] < cutoff]
        for key in stale_keys:
            del self._hits[key]

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        rpm = self._current_rpm()
        if rpm <= 0 or request.url.path in {"/health", "/api/v1/chat/status"}:
            return await call_next(request)

        now = time.monotonic()
        self._prune(now)
        client_ip = self._client_ip(request)
        bucket = self._hits.setdefault(client_ip, deque())
        cutoff = now - 60.0
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= rpm:
            retry_after = max(1, int(60.0 - (now - bucket[0])))
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please retry shortly."},
                headers={"Retry-After": str(retry_after)},
            )

        bucket.append(now)
        return await call_next(request)
