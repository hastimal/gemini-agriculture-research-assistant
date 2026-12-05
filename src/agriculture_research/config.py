"""Configuration management and secret-redacted structured logging."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ResearchMode = Literal["auto", "demo", "live"]

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{10,}"),
    re.compile(r"ya29\.[0-9A-Za-z\-_.]+"),
    re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(
        r"(?P<key>(?:gemini[_-]?api[_-]?key|google[_-]?api[_-]?key|api[_-]?key|secret|token|password|authorization))"
        r"\s*[:=]\s*['\"]?(?P<val>[^\s,'\"&;]+)['\"]?",
        re.IGNORECASE,
    ),
)

_SENSITIVE_FIELD_NAMES: tuple[str, ...] = (
    "api_key",
    "apikey",
    "secret",
    "token",
    "password",
    "credential",
    "authorization",
    "bearer",
    "prompt",
    "raw_prompt",
    "user_prompt",
    "system_instruction",
    "question_text",
    "raw_question",
    "user_question",
    "answer_text",
    "raw_answer",
    "source_excerpt",
    "direct_snippet",
    "snippet",
    "excerpt",
    "url",
    "uri",
    "personal",
    "email",
    "exception.message",
    "exception.stacktrace",
)


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact API keys, bearer tokens, URL query secrets, and known secret values."""
    if not text:
        return ""
    redacted = text
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            redacted = redacted.replace(secret, "[REDACTED]")
    redacted = _SECRET_PATTERNS[0].sub("[REDACTED]", redacted)
    redacted = _SECRET_PATTERNS[1].sub("[REDACTED]", redacted)
    redacted = _SECRET_PATTERNS[2].sub("Bearer [REDACTED]", redacted)
    redacted = _SECRET_PATTERNS[3].sub(r"\g<key>=[REDACTED]", redacted)
    return redacted


def is_sensitive_key(key: str) -> bool:
    """Return True when a dictionary/attribute key indicates sensitive, URL, or prompt data."""
    lowered = key.lower()
    return any(marker in lowered for marker in _SENSITIVE_FIELD_NAMES)


class RedactingJsonFormatter(logging.Formatter):
    """Structured JSON log formatter with automatic secret redaction."""

    def __init__(self, extra_secrets: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._extra_secrets = extra_secrets

    def format(self, record: logging.LogRecord) -> str:
        message = redact_secrets(record.getMessage(), self._extra_secrets)
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
        }
        structured_extra = getattr(record, "structured_data", None)
        if isinstance(structured_extra, dict):
            safe_extra: dict[str, Any] = {}
            for k, v in structured_extra.items():
                if is_sensitive_key(str(k)):
                    safe_extra[str(k)] = "[REDACTED]"
                elif isinstance(v, str):
                    safe_extra[str(k)] = redact_secrets(v, self._extra_secrets)
                else:
                    safe_extra[str(k)] = v
            payload["context"] = safe_extra
        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            payload["exception"] = redact_secrets(exc_text, self._extra_secrets)
        return json.dumps(payload, default=str)


class Settings(BaseSettings):
    """Application settings loaded strictly from environment variables."""

    model_config = SettingsConfigDict(
        extra="ignore",
        populate_by_name=True,
    )

    gemini_api_key: SecretStr | None = Field(default=None, alias="GEMINI_API_KEY")
    google_api_key: SecretStr | None = Field(default=None, alias="GOOGLE_API_KEY")
    gemini_model: str = Field(default="gemini-3.8-flash", alias="GEMINI_MODEL")
    gemini_fallback_model: str = Field(
        default="gemini-3.5-flash-lite",
        alias="GEMINI_FALLBACK_MODEL",
    )
    agri_research_mode: ResearchMode = Field(default="auto", alias="AGRI_RESEARCH_MODE")
    agri_max_research_questions: int = Field(
        default=4,
        ge=1,
        le=8,
        alias="AGRI_MAX_RESEARCH_QUESTIONS",
    )
    agri_execution_surface: Literal["ui", "cli", "api"] = Field(
        default="api",
        alias="AGRI_EXECUTION_SURFACE",
    )
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    otel_service_name: str = Field(
        default="gemini-agriculture-research-assistant",
        alias="OTEL_SERVICE_NAME",
    )
    otel_service_version: str = Field(
        default="0.3.3",
        alias="OTEL_SERVICE_VERSION",
    )
    otel_deployment_environment: str = Field(
        default="local",
        alias="OTEL_DEPLOYMENT_ENVIRONMENT",
    )
    otel_exporter_otlp_endpoint: str | None = Field(
        default=None,
        alias="OTEL_EXPORTER_OTLP_ENDPOINT",
    )
    grafana_url: str = Field(
        default="http://localhost:3000",
        alias="GRAFANA_URL",
    )
    prometheus_url: str = Field(
        default="http://localhost:9090",
        alias="PROMETHEUS_URL",
    )
    tempo_url: str = Field(
        default="http://localhost:3200",
        alias="TEMPO_URL",
    )
    tempo_internal_url: str | None = Field(
        default=None,
        alias="TEMPO_INTERNAL_URL",
    )
    agri_shared_runs_dir: str = Field(
        default="/tmp/agriculture_research_runs",
        alias="AGRI_SHARED_RUNS_DIR",
    )
    adk_dev_ui_url: str = Field(
        default="http://localhost:8000",
        alias="ADK_DEV_UI_URL",
    )

    @field_validator(
        "gemini_model",
        "gemini_fallback_model",
        "log_level",
        "otel_service_name",
        "otel_service_version",
        "otel_deployment_environment",
        "otel_exporter_otlp_endpoint",
        "grafana_url",
        "prometheus_url",
        "tempo_url",
        "tempo_internal_url",
        mode="before",
    )
    @classmethod
    def _strip_quotes(cls, value: Any) -> Any:
        if value is None:
            return None
        text = str(value).strip()
        if (text.startswith('"') and text.endswith('"')) or (
            text.startswith("'") and text.endswith("'")
        ):
            text = text[1:-1].strip()
        return text or None

    @field_validator("gemini_api_key", "google_api_key", mode="before")
    @classmethod
    def _clean_secret(cls, value: Any) -> Any:
        if value is None:
            return None
        raw = (
            value.get_secret_value().strip() if isinstance(value, SecretStr) else str(value).strip()
        )
        if (raw.startswith('"') and raw.endswith('"')) or (
            raw.startswith("'") and raw.endswith("'")
        ):
            raw = raw[1:-1].strip()
        placeholders = {
            "",
            "xxx",
            "your_api_key_here",
            "your_gemini_api_key_here",
            "changeme",
            "replace_me",
        }
        if raw.lower() in placeholders:
            return None
        return raw

    @field_validator("agri_research_mode", mode="before")
    @classmethod
    def _normalize_mode(cls, value: Any) -> str:
        if value is None:
            return "auto"
        normalized = str(value).strip().lower()
        if normalized not in {"auto", "demo", "live"}:
            raise ValueError(
                f"Invalid AGRI_RESEARCH_MODE '{value}'. Expected one of: auto, demo, live."
            )
        return normalized

    @field_validator("agri_execution_surface", mode="before")
    @classmethod
    def _normalize_surface(cls, value: Any) -> str:
        if value is None:
            return "api"
        normalized = str(value).strip().lower()
        return normalized if normalized in {"ui", "cli", "api"} else "api"

    def resolved_api_key(self) -> str | None:
        """Return the configured Gemini/Google API key string, or None if unavailable."""
        if self.gemini_api_key is not None:
            val = self.gemini_api_key.get_secret_value().strip()
            if val:
                return val
        if self.google_api_key is not None:
            val = self.google_api_key.get_secret_value().strip()
            if val:
                return val
        env_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if env_key:
            cleaned = self._clean_secret(env_key)
            if isinstance(cleaned, str) and cleaned:
                return cleaned
        return None

    def has_live_credentials(self) -> bool:
        """Return True if a usable Gemini API key is available."""
        return self.resolved_api_key() is not None

    def resolve_execution_mode(
        self, requested_mode: ResearchMode | None = None
    ) -> Literal["demo", "live"]:
        """Resolve effective workflow execution mode ('demo' or 'live').

        Raises:
            ConfigurationError: If 'live' mode is explicitly requested without credentials.
        """
        mode = requested_mode or self.agri_research_mode
        if mode == "demo":
            return "demo"
        if mode == "live":
            if not self.has_live_credentials():
                raise ConfigurationError(
                    "Live Gemini mode requires GEMINI_API_KEY in your environment, "
                    "but no valid key was found. Set GEMINI_API_KEY or switch to demo mode."
                )
            return "live"
        return "live" if self.has_live_credentials() else "demo"


class ConfigurationError(ValueError):
    """Raised when required configuration or credentials are missing or invalid."""


def configure_logging(app_settings: Settings | None = None) -> logging.Logger:
    """Configure structured JSON logging on the package root logger with secret redaction."""
    cfg = app_settings or get_settings()
    logger = logging.getLogger("agriculture_research")
    level = getattr(logging, cfg.log_level.upper(), logging.INFO)
    logger.setLevel(level)

    known_secrets: list[str] = []
    key = cfg.resolved_api_key()
    if key:
        known_secrets.append(key)

    formatter = RedactingJsonFormatter(extra_secrets=tuple(known_secrets))
    if not logger.handlers:
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    else:
        for existing_handler in logger.handlers:
            existing_handler.setFormatter(formatter)
    logger.propagate = False
    return logger


def get_settings() -> Settings:
    """Load fresh Settings from environment variables."""
    return Settings()
