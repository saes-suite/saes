"""Environment-driven server configuration for SAES REST API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

SameSiteMode = Literal["lax", "strict", "none"]


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float(raw: str | None, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _parse_optional_positive_float(raw: str | None, default: float | None) -> float | None:
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return value if value > 0 else None


def _parse_optional_positive_int(raw: str | None, default: int | None) -> int | None:
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return value if value > 0 else None


def _parse_samesite(raw: str | None) -> SameSiteMode:
    val = (raw or "lax").strip().lower()
    if val == "strict":
        return "strict"
    if val == "none":
        return "none"
    return "lax"


def _parse_cors_origins(raw: str | None) -> list[str]:
    if raw is None or not raw.strip():
        return ["*"]
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["*"]


@dataclass(frozen=True)
class ServerConfig:
    """Resolved runtime server settings read from environment variables.

    In default single-user mode (``multiuser_mode=False``), storage behaves as a
    single default workspace directly backed by ``SAES_DATASETS_DIR`` with no
    session cookies, quotas, or TTL eviction unless explicitly configured.
    """

    multiuser_mode: bool = False
    session_secret: str | None = None
    cookie_name: str = "saes_session"
    cookie_secure: bool = False
    cookie_samesite: SameSiteMode = "lax"
    session_ttl_hours: float = 24.0
    cleanup_interval_minutes: float = 30.0
    max_upload_mb: float | None = None
    max_datasets_per_session: int | None = None
    expose_builtins: bool = False
    cors_origins: tuple[str, ...] = ("*",)
    rate_limit_rpm: int = 0
    trust_proxy_headers: bool = False

    @property
    def max_upload_bytes(self) -> int | None:
        """Maximum allowed upload payload in bytes, or ``None`` if unlimited."""
        if self.max_upload_mb is None or self.max_upload_mb <= 0:
            return None
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def cookie_max_age_seconds(self) -> int:
        """Cookie lifetime in seconds aligned with the session TTL."""
        return max(300, int(self.session_ttl_hours * 3600))

    def require_session_secret(self) -> str:
        """Return the HMAC signing secret required in multi-user mode."""
        if not self.session_secret or not self.session_secret.strip():
            raise RuntimeError(
                "SAES_SESSION_SECRET must be set to a non-empty secret when SAES_MULTIUSER_MODE=true."
            )
        return self.session_secret.strip()


def get_server_config() -> ServerConfig:
    """Read current SAES server configuration from environment variables."""
    multiuser = _parse_bool(os.getenv("SAES_MULTIUSER_MODE"), default=False)
    ttl_hours = max(0.01, _parse_float(os.getenv("SAES_SESSION_TTL_HOURS"), default=24.0))
    cleanup_minutes = max(0.1, _parse_float(os.getenv("SAES_CLEANUP_INTERVAL_MINUTES"), default=30.0))

    default_max_upload_mb = 20.0 if multiuser else None
    default_max_datasets = 20 if multiuser else None

    max_upload_mb = _parse_optional_positive_float(os.getenv("SAES_MAX_UPLOAD_MB"), default_max_upload_mb)
    max_datasets = _parse_optional_positive_int(os.getenv("SAES_MAX_DATASETS_PER_SESSION"), default_max_datasets)
    expose_builtins = _parse_bool(os.getenv("SAES_EXPOSE_BUILTINS"), default=multiuser)

    raw_rpm = _parse_optional_positive_int(os.getenv("SAES_RATE_LIMIT_RPM"), default=None)
    rate_limit_rpm = raw_rpm or 0

    raw_secret = os.getenv("SAES_SESSION_SECRET")
    session_secret = raw_secret.strip() if raw_secret and raw_secret.strip() else None

    cookie_name = (os.getenv("SAES_COOKIE_NAME") or "saes_session").strip() or "saes_session"

    return ServerConfig(
        multiuser_mode=multiuser,
        session_secret=session_secret,
        cookie_name=cookie_name,
        cookie_secure=_parse_bool(os.getenv("SAES_COOKIE_SECURE"), default=False),
        cookie_samesite=_parse_samesite(os.getenv("SAES_COOKIE_SAMESITE")),
        session_ttl_hours=ttl_hours,
        cleanup_interval_minutes=cleanup_minutes,
        max_upload_mb=max_upload_mb,
        max_datasets_per_session=max_datasets,
        expose_builtins=expose_builtins,
        cors_origins=tuple(_parse_cors_origins(os.getenv("SAES_CORS_ORIGINS"))),
        rate_limit_rpm=rate_limit_rpm,
        trust_proxy_headers=_parse_bool(os.getenv("SAES_TRUST_PROXY_HEADERS"), default=False),
    )
