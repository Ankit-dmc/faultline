"""Configuration management for FaultLine via environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    provider: Literal["fixture", "gemini"] = Field(
        default="fixture", alias="FAULTLINE_PROVIDER"
    )
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    google_api_key: str | None = Field(default=None, alias="GOOGLE_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    gemini_temperature: float = Field(default=0.0, alias="GEMINI_TEMPERATURE")

    tasks_dir: Path = Field(
        default=PROJECT_ROOT / "agent_tasks" / "re2-ob", alias="FAULTLINE_TASKS_DIR"
    )
    answers_path: Path = Field(
        default=PROJECT_ROOT / "agent_tasks" / "re2-ob.answers.jsonl",
        alias="FAULTLINE_ANSWERS_PATH",
    )
    cohort_path: Path = Field(
        default=PROJECT_ROOT / "eval" / "cohort.json", alias="FAULTLINE_COHORT_PATH"
    )

    db_path: Path = Field(
        default=PROJECT_ROOT / "runs" / "faultline.sqlite", alias="FAULTLINE_DB_PATH"
    )
    checkpoint_db_path: Path = Field(
        default=PROJECT_ROOT / "runs" / "checkpoints.sqlite",
        alias="FAULTLINE_CHECKPOINT_DB_PATH",
    )

    worker_timeout_s: float = Field(default=25.0, alias="FAULTLINE_WORKER_TIMEOUT_S")
    planner_timeout_s: float = Field(default=20.0, alias="FAULTLINE_PLANNER_TIMEOUT_S")
    judge_timeout_s: float = Field(default=25.0, alias="FAULTLINE_JUDGE_TIMEOUT_S")
    max_attempts: int = Field(default=3, alias="FAULTLINE_MAX_ATTEMPTS")
    retry_initial_s: float = Field(default=0.15, alias="FAULTLINE_RETRY_INITIAL_S")
    retry_backoff: float = Field(default=2.0, alias="FAULTLINE_RETRY_BACKOFF")
    max_reinvestigations: int = Field(default=1, alias="FAULTLINE_MAX_REINVESTIGATIONS")
    recursion_limit: int = Field(default=25, alias="FAULTLINE_RECURSION_LIMIT")
    max_tool_calls_per_run: int = Field(
        default=30, alias="FAULTLINE_MAX_TOOL_CALLS_PER_RUN"
    )
    max_llm_calls_per_run: int = Field(
        default=15, alias="FAULTLINE_MAX_LLM_CALLS_PER_RUN"
    )
    max_cost_usd_per_run: float = Field(
        default=0.25, alias="FAULTLINE_MAX_COST_USD_PER_RUN"
    )

    allowed_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        alias="FAULTLINE_ALLOWED_ORIGINS",
    )

    @property
    def effective_gemini_api_key(self) -> str | None:
        return self.gemini_api_key or self.google_api_key

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    def resolve_path(self, path: Path) -> Path:
        return path if path.is_absolute() else PROJECT_ROOT / path


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
