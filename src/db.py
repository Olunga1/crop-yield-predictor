"""Optional persistence of predictions to PostgreSQL (or SQLite fallback).

The API logs each prediction request/response so they can be analysed later in
the dashboard. If the database is unavailable the API still works; logging is
best-effort.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session

from src.config import settings


class Base(DeclarativeBase):
    pass


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))
    crop_type = Column(String(32))
    soil_type = Column(String(32))
    region = Column(String(32))
    prediction = Column(Float)
    lower = Column(Float)
    upper = Column(Float)
    inputs = Column(Text)


_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = create_engine(settings.database_url, future=True)
    return _engine


def init_db() -> None:
    """Create tables if they do not exist."""
    Base.metadata.create_all(get_engine())


def log_prediction(payload: dict, result: dict) -> None:
    """Persist a single prediction. Best-effort: swallows DB errors."""
    try:
        init_db()
        with Session(get_engine()) as session:
            session.add(
                PredictionLog(
                    crop_type=payload.get("crop_type"),
                    soil_type=payload.get("soil_type"),
                    region=payload.get("region"),
                    prediction=result.get("prediction"),
                    lower=result.get("lower"),
                    upper=result.get("upper"),
                    inputs=json.dumps(payload),
                )
            )
            session.commit()
    except Exception:  # noqa: BLE001 - logging must never break predictions
        pass
