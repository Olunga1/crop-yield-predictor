"""Data ingestion & preprocessing pipeline.

Responsible for getting raw crop-yield data into a clean, validated frame ready
for feature engineering. If no raw file exists, a synthetic dataset is created
so downstream steps always have data to work with.
"""
from __future__ import annotations

import pandas as pd

from src import data_gen
from src.config import (
    CROP_TYPES,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    SOIL_TYPES,
    TARGET,
    ensure_dirs,
)

REQUIRED_COLUMNS = [
    "year",
    "region",
    "latitude",
    "longitude",
    "crop_type",
    "soil_type",
    "rainfall_mm",
    "avg_temp_c",
    "sunlight_hours",
    "soil_ph",
    "soil_organic_matter",
    "fertilizer_n",
    "fertilizer_p",
    "fertilizer_k",
    "irrigation",
    "pesticide_kg",
]


def load_raw(generate_if_missing: bool = True) -> pd.DataFrame:
    """Load the raw dataset, generating a synthetic one if it is missing."""
    ensure_dirs()
    if not RAW_DATA_PATH.exists():
        if not generate_if_missing:
            raise FileNotFoundError(f"Raw data not found at {RAW_DATA_PATH}")
        data_gen.write_raw()
    return pd.read_csv(RAW_DATA_PATH)


def validate(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Validate schema and basic value ranges, returning the frame unchanged."""
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if require_target and TARGET not in df.columns:
        raise ValueError(f"Missing target column: {TARGET}")

    invalid_crops = set(df["crop_type"].unique()) - set(CROP_TYPES)
    if invalid_crops:
        raise ValueError(f"Unknown crop types: {sorted(invalid_crops)}")
    invalid_soils = set(df["soil_type"].unique()) - set(SOIL_TYPES)
    if invalid_soils:
        raise ValueError(f"Unknown soil types: {sorted(invalid_soils)}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate, drop impossible values and impute remaining gaps."""
    df = df.drop_duplicates().copy()

    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    df = df[df["rainfall_mm"] >= 0]
    df = df[df["soil_ph"].between(0, 14)]
    if TARGET in df.columns:
        df = df[df[TARGET] > 0]
    return df.reset_index(drop=True)


def run(generate_if_missing: bool = True, persist: bool = True) -> pd.DataFrame:
    """Execute the full ingestion + cleaning pipeline."""
    df = load_raw(generate_if_missing=generate_if_missing)
    df = validate(df, require_target=TARGET in df.columns)
    df = clean(df)
    if persist:
        ensure_dirs()
        df.to_parquet(PROCESSED_DATA_PATH, index=False)
    return df


if __name__ == "__main__":
    frame = run()
    print(f"Processed {len(frame):,} rows -> {PROCESSED_DATA_PATH}")
