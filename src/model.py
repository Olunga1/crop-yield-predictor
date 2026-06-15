"""Model training, evaluation, persistence and prediction.

Uses a ``RandomForestRegressor`` so prediction uncertainty can be estimated
directly from the spread of the individual trees (no extra calibration needed).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src import features, pipeline
from src.config import METRICS_PATH, MODEL_PATH, TARGET, ensure_dirs, settings


@dataclass
class TrainResult:
    """Container returned by :func:`train`."""

    model: Pipeline
    metrics: dict[str, float]
    feature_importances: dict[str, float] = field(default_factory=dict)


def build_model() -> Pipeline:
    """Assemble the preprocessing + RandomForest pipeline."""
    return Pipeline(
        [
            ("preprocess", features.build_preprocessor()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    max_depth=18,
                    min_samples_leaf=3,
                    n_jobs=-1,
                    random_state=settings.random_seed,
                ),
            ),
        ]
    )


def _extract_importances(model: Pipeline) -> dict[str, float]:
    pre = model.named_steps["preprocess"]
    reg = model.named_steps["regressor"]
    names = features.feature_names(pre)
    importances = reg.feature_importances_
    pairs = sorted(
        zip(names, importances, strict=False), key=lambda kv: kv[1], reverse=True
    )
    return {name: float(value) for name, value in pairs}


def train(df: pd.DataFrame | None = None, persist: bool = True) -> TrainResult:
    """Train the model, evaluate on a hold-out split and optionally persist it."""
    if df is None:
        df = pipeline.run()
    df = features.add_domain_features(df)

    x = df[features.NUMERIC_FEATURES + features.CATEGORICAL]
    y = df[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=settings.random_seed
    )

    model = build_model()
    model.fit(x_train, y_train)

    preds = model.predict(x_test)
    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "mae": float(mean_absolute_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds)),
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
    }
    importances = _extract_importances(model)

    if persist:
        ensure_dirs()
        joblib.dump(model, MODEL_PATH)
        with open(METRICS_PATH, "w") as fh:
            json.dump({"metrics": metrics, "feature_importances": importances}, fh, indent=2)

    return TrainResult(model=model, metrics=metrics, feature_importances=importances)


def load_model(train_if_missing: bool = True) -> Pipeline:
    """Load the persisted model, training one on the fly if absent."""
    if not MODEL_PATH.exists():
        if not train_if_missing:
            raise FileNotFoundError(f"No model at {MODEL_PATH}. Run training first.")
        train()
    return joblib.load(MODEL_PATH)


def predict_with_interval(
    model: Pipeline, df: pd.DataFrame, confidence: float = 0.90
) -> pd.DataFrame:
    """Predict yield with a confidence interval from the tree ensemble.

    Returns a frame with ``prediction``, ``lower``, ``upper`` and ``std``.
    """
    df = features.add_domain_features(df)
    x = df[features.NUMERIC_FEATURES + features.CATEGORICAL]

    pre = model.named_steps["preprocess"]
    reg = model.named_steps["regressor"]
    x_transformed = pre.transform(x)

    # Stack per-tree predictions: shape (n_trees, n_samples).
    tree_preds = np.stack([est.predict(x_transformed) for est in reg.estimators_])
    mean = tree_preds.mean(axis=0)
    std = tree_preds.std(axis=0)

    # Normal approximation for the interval.
    z = {0.80: 1.2816, 0.90: 1.6449, 0.95: 1.9600, 0.99: 2.5758}.get(
        round(confidence, 2), 1.6449
    )
    lower = (mean - z * std).clip(min=0.0)
    upper = mean + z * std

    return pd.DataFrame(
        {
            "prediction": mean.round(3),
            "lower": lower.round(3),
            "upper": upper.round(3),
            "std": std.round(3),
        }
    )


if __name__ == "__main__":
    result = train()
    print("Training complete. Metrics:")
    print(json.dumps(result.metrics, indent=2))
