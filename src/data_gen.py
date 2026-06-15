"""Synthetic FAO/USDA-style crop yield dataset generator.

The platform ships with a generator so the whole pipeline (training, API,
dashboard) runs end-to-end without downloading external data. The synthetic
data encodes realistic agronomic relationships between weather, soil,
fertilizer and yield, so a model trained on it learns meaningful patterns.

To use *real* data instead, drop a CSV with the same columns at
``data/raw/crop_yield_raw.csv`` and skip generation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CROP_TYPES, RAW_DATA_PATH, SOIL_TYPES, ensure_dirs, settings

# Approximate bounding boxes (lat, lon) for a few growing regions, used to
# place each record on a map in the dashboard.
REGIONS = {
    "US-Midwest": (38.0, 45.0, -98.0, -85.0),
    "US-Plains": (33.0, 41.0, -103.0, -96.0),
    "EU-West": (45.0, 53.0, -2.0, 9.0),
    "EA-Kenya": (-1.5, 1.5, 34.0, 38.0),
    "SA-Brazil": (-24.0, -12.0, -57.0, -45.0),
}

# Baseline yield potential (t/ha) per crop under good conditions.
CROP_BASE_YIELD = {
    "maize": 9.5,
    "wheat": 5.5,
    "rice": 7.0,
    "soybean": 3.2,
    "sorghum": 4.5,
}

# Relative soil quality multiplier.
SOIL_QUALITY = {
    "loam": 1.0,
    "silt": 0.95,
    "clay": 0.85,
    "peaty": 0.80,
    "sandy": 0.72,
}


def generate(n_rows: int | None = None, seed: int | None = None) -> pd.DataFrame:
    """Generate a synthetic crop-yield dataset with realistic relationships."""
    n_rows = n_rows or settings.synthetic_rows
    seed = settings.random_seed if seed is None else seed
    rng = np.random.default_rng(seed)

    region_names = list(REGIONS)
    region = rng.choice(region_names, size=n_rows)
    lat = np.empty(n_rows)
    lon = np.empty(n_rows)
    for name, (lat_lo, lat_hi, lon_lo, lon_hi) in REGIONS.items():
        mask = region == name
        lat[mask] = rng.uniform(lat_lo, lat_hi, mask.sum())
        lon[mask] = rng.uniform(lon_lo, lon_hi, mask.sum())

    crop = rng.choice(CROP_TYPES, size=n_rows)
    soil = rng.choice(SOIL_TYPES, size=n_rows)
    year = rng.integers(2005, 2024, size=n_rows)

    # Weather / agronomic inputs.
    rainfall_mm = rng.normal(650, 180, n_rows).clip(120, 1400)
    avg_temp_c = rng.normal(21, 4.5, n_rows).clip(8, 36)
    sunlight_hours = rng.normal(7.5, 1.3, n_rows).clip(3.5, 11)
    soil_ph = rng.normal(6.4, 0.6, n_rows).clip(4.2, 8.5)
    soil_organic_matter = rng.normal(3.2, 1.1, n_rows).clip(0.5, 7.5)
    fertilizer_n = rng.normal(110, 45, n_rows).clip(0, 260)  # kg N / ha
    fertilizer_p = rng.normal(45, 20, n_rows).clip(0, 140)
    fertilizer_k = rng.normal(60, 25, n_rows).clip(0, 180)
    irrigation = rng.binomial(1, 0.45, n_rows)
    pesticide_kg = rng.normal(2.4, 1.1, n_rows).clip(0, 7)

    base = np.array([CROP_BASE_YIELD[c] for c in crop])
    soil_mult = np.array([SOIL_QUALITY[s] for s in soil])

    # Gaussian responses around agronomic optima.
    rain_opt = np.exp(-((rainfall_mm - 750) ** 2) / (2 * 260**2))
    temp_opt = np.exp(-((avg_temp_c - 22) ** 2) / (2 * 5.5**2))
    ph_opt = np.exp(-((soil_ph - 6.5) ** 2) / (2 * 0.9**2))

    # Diminishing-returns nitrogen response (Mitscherlich-like).
    n_response = 1 - np.exp(-fertilizer_n / 90)
    p_response = 1 - np.exp(-fertilizer_p / 50)
    k_response = 1 - np.exp(-fertilizer_k / 70)

    sun_response = 0.6 + 0.4 * (sunlight_hours / 11)
    om_response = 0.7 + 0.3 * (soil_organic_matter / 7.5)
    irrigation_boost = 1 + 0.18 * irrigation * (rainfall_mm < 600)

    yield_t_per_ha = (
        base
        * soil_mult
        * (0.35 + 0.65 * rain_opt)
        * (0.40 + 0.60 * temp_opt)
        * (0.55 + 0.45 * ph_opt)
        * (0.45 + 0.55 * n_response)
        * (0.75 + 0.25 * p_response)
        * (0.80 + 0.20 * k_response)
        * sun_response
        * om_response
        * irrigation_boost
    )
    # Mild year trend (genetic gain) + noise.
    yield_t_per_ha *= 1 + 0.006 * (year - 2005)
    yield_t_per_ha += rng.normal(0, 0.45, n_rows)
    yield_t_per_ha = yield_t_per_ha.clip(0.2, None)

    return pd.DataFrame(
        {
            "year": year,
            "region": region,
            "latitude": lat.round(4),
            "longitude": lon.round(4),
            "crop_type": crop,
            "soil_type": soil,
            "rainfall_mm": rainfall_mm.round(1),
            "avg_temp_c": avg_temp_c.round(2),
            "sunlight_hours": sunlight_hours.round(2),
            "soil_ph": soil_ph.round(2),
            "soil_organic_matter": soil_organic_matter.round(2),
            "fertilizer_n": fertilizer_n.round(1),
            "fertilizer_p": fertilizer_p.round(1),
            "fertilizer_k": fertilizer_k.round(1),
            "irrigation": irrigation.astype(int),
            "pesticide_kg": pesticide_kg.round(2),
            "yield_t_per_ha": yield_t_per_ha.round(3),
        }
    )


def write_raw(n_rows: int | None = None, seed: int | None = None) -> str:
    """Generate the dataset and persist it to the raw data path."""
    ensure_dirs()
    df = generate(n_rows=n_rows, seed=seed)
    df.to_csv(RAW_DATA_PATH, index=False)
    return str(RAW_DATA_PATH)


if __name__ == "__main__":
    path = write_raw()
    print(f"Wrote synthetic dataset to {path}")
