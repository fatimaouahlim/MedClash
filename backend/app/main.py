"""FastAPI application entrypoint for the MedClash Cloud backend."""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.analyze import router as analyze_router
from backend.app.api.health import router as health_router
from backend.app.api.medications import router as medications_router
from backend.app.core.config import get_server_settings
from backend.app.core.logging import configure_server_logging

logger = configure_server_logging()


def create_app() -> FastAPI:
    """Build and configure the FastAPI Cloud application."""
    settings = get_server_settings()
    app = FastAPI(
        title=settings.service_name,
        version=settings.version,
        description="Backend HTTPS MedClash (RxNorm, OpenFDA et explications Gemini).",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def limit_request_size(request: Request, call_next: object) -> JSONResponse:
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > settings.max_request_bytes:
                    return JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content={"detail": "Requête trop volumineuse."},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "En-tête Content-Length invalide."},
                )
        return await call_next(request)  # type: ignore[misc]

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled backend error: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Erreur interne du serveur Cloud."},
        )

    app.include_router(health_router)
    app.include_router(analyze_router)
    app.include_router(medications_router)
    return app


app = create_app()
