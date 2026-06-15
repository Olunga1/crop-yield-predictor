"""Feature engineering for crop yield prediction.

Combines agronomic domain knowledge (NPK balance, growing-degree-days,
water availability) with a scikit-learn preprocessing pipeline that one-hot
encodes categoricals and scales numerics.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Raw model inputs (everything the API/dashboard provides).
BASE_NUMERIC = [
    "year",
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
CATEGORICAL = ["crop_type", "soil_type", "region"]

# Engineered numeric features added by :func:`add_domain_features`.
DERIVED_NUMERIC = [
    "total_npk",
    "n_to_p_ratio",
    "growing_degree_days",
    "water_availability",
    "ph_deviation",
]

NUMERIC_FEATURES = BASE_NUMERIC + DERIVED_NUMERIC


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add agronomic features derived from the raw inputs."""
    df = df.copy()
    df["total_npk"] = df["fertilizer_n"] + df["fertilizer_p"] + df["fertilizer_k"]
    df["n_to_p_ratio"] = df["fertilizer_n"] / (df["fertilizer_p"] + 1.0)
    # Growing-degree-days proxy over a season (base temperature 10C, 150 days).
    df["growing_degree_days"] = (df["avg_temp_c"] - 10).clip(lower=0) * 150
    # Effective water = rainfall plus an irrigation allowance.
    df["water_availability"] = df["rainfall_mm"] + df["irrigation"] * 200
    df["ph_deviation"] = (df["soil_ph"] - 6.5).abs()
    return df


def build_preprocessor() -> ColumnTransformer:
    """Build the column transformer used inside the model pipeline."""
    numeric_pipe = Pipeline([("scaler", StandardScaler())])
    categorical_pipe = Pipeline(
        [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL),
        ],
        remainder="drop",
    )


def feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return output feature names from a fitted preprocessor."""
    names: list[str] = list(NUMERIC_FEATURES)
    ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    names.extend(ohe.get_feature_names_out(CATEGORICAL).tolist())
    return names
