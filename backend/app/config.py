"""Application configuration loaded from environment variables."""

import os
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv


# Load .env from the backend directory (works regardless of CWD)
_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_FILE)



def _safe_int_env(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


class Config:
    """Base configuration for the SmartXSense backend."""

    # Do not enable the interactive debugger by default (run.py also disables use_debugger).
    DEBUG = False
    TESTING = False
    SECRET_KEY = os.getenv("SECRET_KEY")
    _DEFAULT_DB = Path(__file__).resolve().parent.parent / "instance" / "smartxsense.db"
    _raw_db = os.getenv("DATABASE_URL", "")
    if not _raw_db or _raw_db == "sqlite:///smartxsense.db":
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{_DEFAULT_DB.as_posix()}"
    else:
        SQLALCHEMY_DATABASE_URI = _raw_db
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY")
    JWT_ACCESS_TOKEN_EXPIRES = timedelta(seconds=int(os.getenv("JWT_ACCESS_TOKEN_EXPIRES", "3600")))
    JWT_REFRESH_TOKEN_EXPIRES = timedelta(days=int(os.getenv("JWT_REFRESH_TOKEN_EXPIRES_DAYS", "30")))
    CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:5174,http://127.0.0.1:5173,http://127.0.0.1:5174").split(",")
    UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", str(Path(__file__).resolve().parents[2] / "storage" / "uploads"))
    PROCESSED_DATA_FOLDER = os.getenv("PROCESSED_DATA_FOLDER", str(Path(__file__).resolve().parents[2] / "ml_engine" / "data" / "processed"))
    FEATURES_DATA_FOLDER = os.getenv("FEATURES_DATA_FOLDER", str(Path(__file__).resolve().parents[2] / "ml_engine" / "data" / "features"))
    FORECAST_HISTORY_ROOT = os.getenv(
        "FORECAST_HISTORY_ROOT",
        str(Path(__file__).resolve().parents[2] / "ml_engine" / "artifacts" / "history"),
    )
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_UPLOAD_BYTES", str(50 * 1024 * 1024)))

    # LLM Explanation & Schema Discovery Layer Configuration
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    GROQ_TIMEOUT_SECONDS = _safe_int_env("GROQ_TIMEOUT_SECONDS", 12)
    GROQ_SCHEMA_TIMEOUT_SECONDS = _safe_int_env("GROQ_SCHEMA_TIMEOUT_SECONDS", 10)
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    OLLAMA_TIMEOUT_SECONDS = _safe_int_env("OLLAMA_TIMEOUT_SECONDS", 40)
    OLLAMA_SCHEMA_TIMEOUT_SECONDS = _safe_int_env("OLLAMA_SCHEMA_TIMEOUT_SECONDS", 30)
    OLLAMA_HEALTH_TIMEOUT_SECONDS = _safe_int_env("OLLAMA_HEALTH_TIMEOUT_SECONDS", 3)
    LLM_EXPLANATION_MAX_TOKENS = _safe_int_env("LLM_EXPLANATION_MAX_TOKENS", 600, minimum=64)
    LLM_SCHEMA_MAX_TOKENS = _safe_int_env("LLM_SCHEMA_MAX_TOKENS", 1400, minimum=128)
