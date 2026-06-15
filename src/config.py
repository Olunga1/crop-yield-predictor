"""Central configuration for the crop yield prediction platform.

Values can be overridden via environment variables (see ``.env.example``).
"""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

RAW_DATA_PATH = RAW_DATA_DIR / "crop_yield_raw.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "crop_yield_processed.parquet"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# Domain knowledge: crops and soil types used across the platform.
CROP_TYPES = ["maize", "wheat", "rice", "soybean", "sorghum"]
SOIL_TYPES = ["clay", "loam", "sandy", "silt", "peaty"]

TARGET = "yield_t_per_ha"


class Settings(BaseSettings):
    """Runtime settings, overridable through environment variables."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./crop_yield.db"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    random_seed: int = 42

    # Number of synthetic records generated when no real dataset is present.
    synthetic_rows: int = 6000


settings = Settings()


def ensure_dirs() -> None:
    """Create the data/artifact directories if they do not yet exist."""
    for directory in (RAW_DATA_DIR, PROCESSED_DATA_DIR, ARTIFACTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
