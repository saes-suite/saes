"""Health check route."""

from fastapi import APIRouter

from saes.server.config import get_server_config
from saes.server.schemas import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Return API health status and runtime mode metadata."""
    cfg = get_server_config()
    return HealthResponse(
        multiuser_mode=cfg.multiuser_mode,
        max_upload_mb=cfg.max_upload_mb,
        max_datasets_per_session=cfg.max_datasets_per_session,
    )
