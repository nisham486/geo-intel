from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.api.routes import router as api_router
from app.core.config import get_settings
from app.core.logging import logger
from app.database.session import SessionLocal, init_db
from app.services.dataset_ingestion import ensure_default_dataset_sources

settings = get_settings()
limiter = Limiter(key_func=get_remote_address, default_limits=[f"{settings.RATE_LIMIT_PER_MINUTE}/minute"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing GEOINTEL database and default dataset sources...")
    init_db()
    db = SessionLocal()
    try:
        ensure_default_dataset_sources(db)
    finally:
        db.close()
    yield
    logger.info("Shutting down GEOINTEL backend.")


app = FastAPI(
    title="GEOINTEL — AI-Powered Visual Geolocation & Intelligence Platform",
    description="Production-oriented REST API for visual geolocation, FAISS similarity retrieval, geospatial analytics, and dataset management.",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled error on {request.url.path}: {exc}")
    detail = (
        f"{type(exc).__name__}: {exc}"
        if settings.DEBUG
        else "Internal server error. Check server logs for details."
    )
    return JSONResponse(
        status_code=500,
        content={"detail": detail},
    )


app.include_router(api_router)
