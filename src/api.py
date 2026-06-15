"""FastAPI application exposing crop-yield prediction endpoints."""
from __future__ import annotations

import json
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException

from src import ab_testing, db
from src import model as model_module
from src.config import METRICS_PATH
from src.schemas import (
    ABTestRequest,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    crop_choices,
    soil_choices,
)

_state: dict = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load (or train) the model once at startup.
    _state["model"] = model_module.load_model()
    try:
        db.init_db()
    except Exception:  # noqa: BLE001 - DB is optional
        pass
    yield
    _state.clear()


app = FastAPI(
    title="Crop Yield Prediction API",
    description="Predict crop yield from weather, soil and fertilizer inputs.",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_model():
    model = _state.get("model")
    if model is None:
        model = model_module.load_model()
        _state["model"] = model
    return model


def _predict_one(req: PredictionRequest) -> PredictionResponse:
    payload = req.model_dump()
    confidence = payload.pop("confidence")
    df = pd.DataFrame([payload])
    result = model_module.predict_with_interval(_get_model(), df, confidence=confidence)
    row = result.iloc[0]
    response = PredictionResponse(
        prediction=float(row["prediction"]),
        lower=float(row["lower"]),
        upper=float(row["upper"]),
        std=float(row["std"]),
        confidence=confidence,
    )
    db.log_prediction(payload, response.model_dump())
    return response


@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "name": "Crop Yield Prediction API",
        "docs": "/docs",
        "endpoints": ["/health", "/predict", "/predict/batch", "/metrics", "/ab-test"],
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=_state.get("model") is not None)


@app.get("/options", tags=["meta"])
def options() -> dict:
    return {"crop_types": crop_choices(), "soil_types": soil_choices()}


@app.post("/predict", response_model=PredictionResponse, tags=["predict"])
def predict(req: PredictionRequest) -> PredictionResponse:
    return _predict_one(req)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["predict"])
def predict_batch(req: BatchPredictionRequest) -> BatchPredictionResponse:
    if not req.items:
        raise HTTPException(status_code=400, detail="items must not be empty")
    return BatchPredictionResponse(results=[_predict_one(item) for item in req.items])


@app.get("/metrics", tags=["model"])
def metrics() -> dict:
    if not METRICS_PATH.exists():
        # Trigger a training run to materialise metrics.
        model_module.train()
    with open(METRICS_PATH) as fh:
        return json.load(fh)


@app.post("/ab-test", tags=["analytics"])
def ab_test(req: ABTestRequest) -> dict:
    base_payload = req.base.model_dump()
    base_payload.pop("confidence", None)
    base_df = pd.DataFrame([base_payload])
    result = ab_testing.compare_strategies_with_model(
        base_row=base_df,
        lever=req.lever,
        control_value=req.control_value,
        treatment_value=req.treatment_value,
        fitted_model=_get_model(),
        n_samples=req.n_samples,
    )
    return {
        "lever": req.lever,
        "control_value": req.control_value,
        "treatment_value": req.treatment_value,
        **result.as_dict(),
    }
