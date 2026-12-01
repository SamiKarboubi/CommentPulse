"""Runtime configuration, read from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_bool(name: str, default: bool = False) -> bool:
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


def _env_list(name: str, default: str) -> list[str]:
    return [item.strip() for item in _env(name, default).split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    youtube_api_key: str | None = field(default_factory=lambda: _env("YOUTUBE_API_KEY"))

    # Optional shared secret. When set, every endpoint except / and /health
    # requires an `X-API-Key` header with this value.
    api_key: str | None = field(default_factory=lambda: _env("API_KEY"))

    # Model source: MLflow Model Registry when MLFLOW_TRACKING_URI is set,
    # otherwise the local pickles produced by `dvc repro`.
    mlflow_tracking_uri: str | None = field(default_factory=lambda: _env("MLFLOW_TRACKING_URI"))
    mlflow_model_uri: str = field(
        default_factory=lambda: _env("MLFLOW_MODEL_URI", "models:/youtube_comments_model@staging")
    )
    model_path: Path = field(
        default_factory=lambda: Path(_env("MODEL_PATH", str(ROOT_DIR / "lgbm_model.pkl")))
    )
    vectorizer_path: Path = field(
        default_factory=lambda: Path(_env("VECTORIZER_PATH", str(ROOT_DIR / "tfidf_vectorizer.pkl")))
    )

    cors_origins: list[str] = field(
        default_factory=lambda: _env_list("CORS_ORIGINS", r"^chrome-extension://[a-p]{32}$")
    )
    rate_limit: str = field(default_factory=lambda: _env("RATE_LIMIT", "60/minute"))
    rate_limit_storage_uri: str = field(default_factory=lambda: _env("RATE_LIMIT_STORAGE_URI", "memory://"))
    trust_proxy: bool = field(default_factory=lambda: _env_bool("TRUST_PROXY"))

    max_comments: int = field(default_factory=lambda: _env_int("MAX_COMMENTS", 1000))
    max_request_bytes: int = field(default_factory=lambda: _env_int("MAX_REQUEST_BYTES", 2 * 1024 * 1024))
    youtube_timeout: int = field(default_factory=lambda: _env_int("YOUTUBE_TIMEOUT", 10))
