"""API settings, read once from environment variables (``LIVERSIRA_*``)."""

import logging
import os
import secrets
from dataclasses import dataclass, field
from functools import lru_cache

log = logging.getLogger(__name__)


def _list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    environment: str = "development"
    database_url: str = "sqlite:///./liversira.db"
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    token_minutes: int = 60 * 12
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"])
    max_upload_mb: float = 10.0
    max_report_chars: int = 20_000
    nlp_device: str | None = None

    @property
    def production(self) -> bool:
        return self.environment == "production"


def load_settings(env: dict[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    environment = env.get("LIVERSIRA_ENV", "development")
    secret = env.get("LIVERSIRA_JWT_SECRET", "")
    if not secret:
        if environment == "production":
            raise RuntimeError("LIVERSIRA_JWT_SECRET must be set when LIVERSIRA_ENV=production")
        secret = secrets.token_urlsafe(32)
        log.warning("LIVERSIRA_JWT_SECRET is not set: using a random secret, so logins end when the server restarts")
    elif environment == "production" and len(secret) < 32:
        raise RuntimeError("LIVERSIRA_JWT_SECRET must be at least 32 characters in production")
    defaults = Settings()
    return Settings(
        environment=environment,
        database_url=env.get("LIVERSIRA_DATABASE_URL", defaults.database_url),
        jwt_secret=secret,
        token_minutes=int(env.get("LIVERSIRA_TOKEN_MINUTES", defaults.token_minutes)),
        cors_origins=_list(env["LIVERSIRA_CORS_ORIGINS"]) if "LIVERSIRA_CORS_ORIGINS" in env else defaults.cors_origins,
        max_upload_mb=float(env.get("LIVERSIRA_MAX_UPLOAD_MB", defaults.max_upload_mb)),
        max_report_chars=int(env.get("LIVERSIRA_MAX_REPORT_CHARS", defaults.max_report_chars)),
        nlp_device=env.get("LIVERSIRA_NLP_DEVICE") or None,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
