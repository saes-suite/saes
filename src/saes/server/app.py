"""FastAPI application factory for SAES."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from saes._version import __version__
from saes.plugins.registry import PluginRegistry
from saes.server.config import get_server_config
from saes.server.routes.analysis import router as analysis_router
from saes.server.routes.datasets import router as datasets_router
from saes.server.routes.health import router as health_router
from saes.server.routes.plugins import router as plugins_router
from saes.server.sessions import RateLimitMiddleware, SessionMiddleware, session_cleanup_loop


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    cfg = get_server_config()
    if cfg.multiuser_mode:
        cfg.require_session_secret()

    stop_event = asyncio.Event()
    cleanup_task = asyncio.create_task(session_cleanup_loop(stop_event))
    try:
        yield
    finally:
        stop_event.set()
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    cfg = get_server_config()
    app = FastAPI(
        title="SAES REST API",
        description="Stochastic Algorithm Evaluation Suite - Automated Statistical Analysis & AI Workbench",
        version=__version__,
        lifespan=_lifespan,
    )

    # Middleware order (innermost -> outermost): Session -> RateLimit -> CORS
    app.add_middleware(SessionMiddleware)
    app.add_middleware(RateLimitMiddleware, rpm_env_var="SAES_RATE_LIMIT_RPM")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    app.include_router(datasets_router)
    app.include_router(analysis_router)
    app.include_router(plugins_router)
    PluginRegistry.mount_api_routers(app)

    return app


app = create_app()


def main() -> None:
    """CLI entry point for running the SAES REST API server via saes-api."""
    import uvicorn

    uvicorn.run("saes.server.app:app", host="0.0.0.0", port=8060, reload=True)


if __name__ == "__main__":
    main()
