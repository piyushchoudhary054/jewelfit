"""Application configuration with .env loading and Gemini API settings."""

from __future__ import annotations

from pathlib import Path
from dotenv import load_dotenv
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env", override=False)


class Settings(BaseSettings):
    app_name: str = "JewelFit API"
    database_url: str = "sqlite:///./jewelfit.db"
    storage_dir: Path = Path("storage")
    max_image_size: int = 1024
    max_vram_gb: float = 5.5
    gemini_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "JEWELFIT_GEMINI_API_KEY"),
    )
    gemini_image_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_IMAGE_MODEL", "JEWELFIT_GEMINI_IMAGE_MODEL"),
    )

    model_config = SettingsConfigDict(
        env_prefix="JEWELFIT_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


settings = Settings()
