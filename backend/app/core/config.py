from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[3]  # geo-intel/
BACKEND_DIR = Path(__file__).resolve().parents[2]  # geo-intel/backend/


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "GEOINTEL"
    APP_ENV: str = "development"
    DEBUG: bool = True
    SECRET_KEY: str = "geointel-dev-secret-key-change-in-production"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    DATABASE_URL: str = f"sqlite:///{(BACKEND_DIR / 'geointel.db').as_posix()}"

    REDIS_URL: str = "redis://localhost:6379/0"
    USE_CELERY: bool = False

    MAX_UPLOAD_SIZE_MB: int = 15
    UPLOAD_DIR: str = str(BACKEND_DIR / "uploads")
    RETENTION_HOURS: int = 72
    STRIP_SENSITIVE_EXIF: bool = True
    ENABLE_RATE_LIMIT: bool = True
    RATE_LIMIT_PER_MINUTE: int = 60

    ML_DEVICE: str = "cpu"
    CLIP_MODEL_NAME: str = "openai/clip-vit-base-patch32"
    BACKBONE_MODEL: str = "resnet50"
    MODEL_ARTIFACTS_DIR: str = str(BASE_DIR / "model_artifacts")
    DATASETS_DIR: str = str(BASE_DIR / "datasets")
    FAISS_INDEX_PATH: str = str(BASE_DIR / "model_artifacts" / "geointel_faiss.index")
    FAISS_META_PATH: str = str(BASE_DIR / "model_artifacts" / "geointel_faiss_meta.json")

    MAPILLARY_ACCESS_TOKEN: str = ""
    GEONAMES_USERNAME: str = "demo"
    USER_AGENT: str = "GEOINTEL-Research/1.0 (https://github.com/example/geo-intel)"

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def is_postgres(self) -> bool:
        return self.DATABASE_URL.startswith("postgresql")

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
    Path(settings.MODEL_ARTIFACTS_DIR).mkdir(parents=True, exist_ok=True)
    Path(settings.DATASETS_DIR).mkdir(parents=True, exist_ok=True)
    return settings
