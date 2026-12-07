"""Centralized configuration for POD Extractor AI.

All tunable values and filesystem locations live here so that every
module reads from a single source of truth. Paths are resolved relative
to the project root (the folder that contains ``backend/``), which keeps
the app portable on Windows regardless of the current working directory.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR: Path = Path(__file__).resolve().parents[2]

ExtractionMode = Literal["background", "pattern"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="POD_",
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "POD Extractor AI"
    app_version: str = "0.4.0"
    phase: int = 4
    host: str = "127.0.0.1"
    port: int = 8000
    reload: bool = False

    log_level: str = "INFO"
    log_max_bytes: int = 5 * 1024 * 1024
    log_backup_count: int = 3

    max_upload_mb: int = 25
    allowed_extensions: tuple[str, ...] = (
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".bmp",
    )

    default_local_model: str = "isnet-general-use"
    local_model_choices: tuple[str, ...] = (
        "isnet-general-use",
        "birefnet-general-lite",
        "birefnet-general",
    )

    # Mode A quality knobs.
    # decontaminate_max_pixels: images up to this many pixels are removed with
    # rembg's foreground decontamination (un-mixes background colour out of the
    # soft edges at the source). 0 disables it entirely; larger images fall
    # back to the plain cutout so 8 GB RAM machines stay safe.
    # alpha_visibility_floor: post-processor edge-refinement zeroes alpha below
    # this value (0-255), killing ghost speckle amplified by the model's
    # per-image min-max mask stretch while keeping visible thin strokes.
    decontaminate_max_pixels: int = 4_000_000
    alpha_visibility_floor: int = 16
    min_image_dimension: int = 16
    max_image_dimension: int = 8000
    max_image_pixels: int = 36_000_000

    # Mode B — AI flat design extraction (Phase 4). API keys are supplied
    # per request from the client and are never persisted to disk or logs.
    ai_default_provider: str = "openai"
    ai_default_openai_model: str = "gpt-image-1"
    ai_default_gemini_model: str = "gemini-2.5-flash-image"
    openai_base_url: str = "https://api.openai.com/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    ai_timeout_seconds: int = 180
    max_prompt_hint_chars: int = 500

    storage_dir: Path = Field(default=BASE_DIR / "storage")
    frontend_dir: Path = Field(default=BASE_DIR / "frontend")

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"Unsupported log level: {value}")
        return level

    @field_validator("decontaminate_max_pixels")
    @classmethod
    def _validate_decontaminate_budget(cls, value: int) -> int:
        if value < 0:
            raise ValueError("decontaminate_max_pixels must be >= 0 (0 disables it)")
        return value

    @field_validator("alpha_visibility_floor")
    @classmethod
    def _validate_alpha_visibility_floor(cls, value: int) -> int:
        if not 0 <= value <= 255:
            raise ValueError("alpha_visibility_floor must be within 0-255")
        return value

    @property
    def temp_dir(self) -> Path:
        return self.storage_dir / "temp"

    @property
    def output_dir(self) -> Path:
        return self.storage_dir / "output"

    @property
    def model_cache_dir(self) -> Path:
        return self.storage_dir / "models"

    @property
    def log_dir(self) -> Path:
        return self.storage_dir / "logs"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def index_file(self) -> Path:
        return self.frontend_dir / "index.html"

    def ensure_directories(self) -> None:
        for path in (
            self.storage_dir,
            self.temp_dir,
            self.output_dir,
            self.model_cache_dir,
            self.log_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
