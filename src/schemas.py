"""Pydantic request/response schemas for the API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.config import CROP_TYPES, SOIL_TYPES

CropType = Literal["maize", "wheat", "rice", "soybean", "sorghum"]
SoilType = Literal["clay", "loam", "sandy", "silt", "peaty"]


class PredictionRequest(BaseModel):
    """Field-level inputs required to predict yield."""

    crop_type: CropType
    soil_type: SoilType
    region: str = Field(default="US-Midwest")
    year: int = Field(default=2024, ge=1980, le=2100)
    rainfall_mm: float = Field(..., ge=0, le=5000, description="Seasonal rainfall (mm)")
    avg_temp_c: float = Field(..., ge=-10, le=55, description="Average temperature (C)")
    sunlight_hours: float = Field(default=7.5, ge=0, le=24)
    soil_ph: float = Field(..., ge=0, le=14)
    soil_organic_matter: float = Field(default=3.0, ge=0, le=20, description="% organic matter")
    fertilizer_n: float = Field(..., ge=0, le=1000, description="Nitrogen (kg/ha)")
    fertilizer_p: float = Field(default=45, ge=0, le=1000, description="Phosphorus (kg/ha)")
    fertilizer_k: float = Field(default=60, ge=0, le=1000, description="Potassium (kg/ha)")
    irrigation: int = Field(default=0, ge=0, le=1)
    pesticide_kg: float = Field(default=2.0, ge=0, le=50)
    confidence: float = Field(default=0.90, ge=0.5, le=0.99)

    model_config = {
        "json_schema_extra": {
            "example": {
                "crop_type": "maize",
                "soil_type": "loam",
                "region": "US-Midwest",
                "year": 2024,
                "rainfall_mm": 720,
                "avg_temp_c": 22.5,
                "sunlight_hours": 8.0,
                "soil_ph": 6.4,
                "soil_organic_matter": 3.5,
                "fertilizer_n": 140,
                "fertilizer_p": 50,
                "fertilizer_k": 60,
                "irrigation": 1,
                "pesticide_kg": 2.5,
                "confidence": 0.9,
            }
        }
    }


class PredictionResponse(BaseModel):
    prediction: float = Field(..., description="Predicted yield (t/ha)")
    lower: float = Field(..., description="Lower bound of confidence interval")
    upper: float = Field(..., description="Upper bound of confidence interval")
    std: float = Field(..., description="Std dev across ensemble trees")
    unit: str = "t/ha"
    confidence: float


class BatchPredictionRequest(BaseModel):
    items: list[PredictionRequest]


class BatchPredictionResponse(BaseModel):
    results: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ABTestRequest(BaseModel):
    """Compare two fertilizer levels for a single field profile via the model."""

    base: PredictionRequest
    lever: Literal["fertilizer_n", "fertilizer_p", "fertilizer_k", "irrigation"] = (
        "fertilizer_n"
    )
    control_value: float = Field(..., ge=0)
    treatment_value: float = Field(..., ge=0)
    n_samples: int = Field(default=200, ge=20, le=2000)


def crop_choices() -> list[str]:
    return list(CROP_TYPES)


def soil_choices() -> list[str]:
    return list(SOIL_TYPES)
