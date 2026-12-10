from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "JewelFit API"
    database_url: str = "sqlite:///./jewelfit.db"
    storage_dir: Path = Path("storage")
    max_image_size: int = 1024
    max_vram_gb: float = 5.5

    model_config = {"env_prefix": "JEWELFIT_"}


settings = Settings()
