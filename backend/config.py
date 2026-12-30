import logging
import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    mongo_url: str = os.getenv("MONGO_URL", "mongodb://localhost:27017/")
    database_name: str = os.getenv("DATABASE_NAME", "college_db")
    mongo_timeout_ms: int = _get_int("MONGO_TIMEOUT_MS", 5000)
    max_query_limit: int = _get_int("MAX_QUERY_LIMIT", 100)
    max_question_length: int = _get_int("MAX_QUESTION_LENGTH", 500)

    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    ollama_api_key: str = os.getenv("OLLAMA_API_KEY", "")
    ollama_timeout_seconds: int = _get_int("OLLAMA_TIMEOUT_SECONDS", 120)
    ollama_fast_timeout_seconds: int = _get_int("OLLAMA_FAST_TIMEOUT_SECONDS", 20)
    ollama_num_ctx: int = _get_int("OLLAMA_NUM_CTX", 2048)

    chroma_path: str = os.getenv("CHROMA_PATH", "backend/chroma_db")
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "student_schemas")
    schema_top_k: int = _get_int("SCHEMA_TOP_K", 3)
    schema_sample_limit: int = _get_int("SCHEMA_SAMPLE_LIMIT", 200)
    schema_cache_ttl_seconds: int = _get_int("SCHEMA_CACHE_TTL_SECONDS", 60)

    cors_origins: str = os.getenv("CORS_ORIGINS", "http://localhost:8501")
    admin_username: str = os.getenv("ADMIN_USERNAME", "admin")
    admin_password: str = os.getenv("ADMIN_PASSWORD", "")
    session_secret: str = os.getenv("SESSION_SECRET", "")
    session_ttl_seconds: int = _get_int("SESSION_TTL_SECONDS", 8 * 60 * 60)
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    @property
    def ollama_request_timeout_seconds(self) -> int:
        """Bound each Ollama request even when the legacy timeout is larger."""
        return max(1, min(self.ollama_timeout_seconds, self.ollama_fast_timeout_seconds))


settings = Settings()


def configure_logging() -> None:
    """Configure structured application logging once."""
    root = logging.getLogger()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    else:
        root.setLevel(level)
