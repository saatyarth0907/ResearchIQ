"""ResearchIQ API. Dependency failures degrade individual routes, not startup."""

import json
import logging
import math
import warnings
from contextlib import asynccontextmanager
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sklearn.exceptions import InconsistentVersionWarning
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from src.config import DATABASE_URL, MODEL_PATH, SUPPORTED_COUNTRIES
from src.models.features import FEATURES, prediction_features


class EventFormatter(logging.Formatter):
    def format(self, record):
        entry = {"level": record.levelname, "event": record.getMessage(), "logger": record.name}
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(EventFormatter())
    logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False
model_state: dict[str, Any] = {}
db_engine = create_engine(DATABASE_URL, pool_pre_ping=True, connect_args={"connect_timeout": 5})


def load_model(path):
    # Only load locally trusted joblib artifacts: pickle can execute code.
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        model = joblib.load(path)
    if list(model.feature_names_in_) != FEATURES:
        raise ValueError("Model features differ from the inference contract")
    probe = float(model.predict(prediction_features("IND", 5.7, 6.7, 5.1))[0])
    if not math.isfinite(probe):
        raise ValueError("Model probe returned a non-finite value")
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_state.clear()
    try:
        model_state["model"] = load_model(MODEL_PATH)
        logger.info("model_loaded", extra={"event": "model_loaded"})
    except Exception:
        logger.exception("model_load_failed", extra={"event": "model_load_failed"})
    try:
        yield
    finally:
        model_state.clear()
        db_engine.dispose()


app = FastAPI(title="ResearchIQ API", version="0.3.0", lifespan=lifespan)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    country_code: str = Field(min_length=3, max_length=3)
    lag_1: float = Field(ge=-100, le=100000)
    lag_2: float = Field(ge=-100, le=100000)
    lag_3: float = Field(ge=-100, le=100000)

    @field_validator("country_code")
    @classmethod
    def country_supported(cls, value):
        value = value.upper()
        if value not in SUPPORTED_COUNTRIES:
            raise ValueError("Unsupported country")
        return value


class PredictionResponse(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    country_code: str
    predicted_inflation: float
    model: str


class InflationRecord(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    year: int = Field(ge=1900, le=2100)
    inflation: float


class InflationResponse(BaseModel):
    country_code: str
    records: list[InflationRecord]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    database_available: bool


@app.get("/health", response_model=HealthResponse)
def health():
    database_available = False
    try:
        with db_engine.connect() as conn:
            # Check required tables as well as connectivity, without modifying data.
            conn.execute(text("SELECT country_code, year, inflation FROM inflation_data LIMIT 0"))
        database_available = True
    except SQLAlchemyError:
        logger.warning("database_health_failed", extra={"event": "database_health_failed"})
    loaded = "model" in model_state
    return {
        "status": "healthy" if loaded and database_available else "degraded",
        "model_loaded": loaded,
        "database_available": database_available,
    }


@app.get("/inflation/{country_code}", response_model=InflationResponse)
def get_inflation(country_code: str):
    country_code = country_code.upper()
    if country_code not in SUPPORTED_COUNTRIES:
        raise HTTPException(status_code=422, detail="Unsupported country")
    try:
        with db_engine.connect() as conn:
            records = (
                conn.execute(
                    text("""
                SELECT year, inflation FROM inflation_data
                WHERE country_code = :country ORDER BY year ASC
            """),
                    {"country": country_code},
                )
                .mappings()
                .all()
            )
        validated = [InflationRecord(**dict(row)) for row in records]
    except SQLAlchemyError as exc:
        logger.exception("inflation_query_failed", extra={"event": "inflation_query_failed"})
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
    except ValueError as exc:
        logger.exception("invalid_stored_data")
        raise HTTPException(status_code=500, detail="Invalid stored inflation data") from exc
    return {"country_code": country_code, "records": validated}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    model = model_state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="ML model unavailable")
    features = prediction_features(
        request.country_code, request.lag_1, request.lag_2, request.lag_3
    )
    try:
        prediction = float(model.predict(features)[0])
        if not math.isfinite(prediction):
            raise ValueError("Non-finite prediction")
    except Exception as exc:
        logger.exception("model_inference_failed", extra={"event": "model_inference_failed"})
        raise HTTPException(status_code=500, detail="Model inference failed") from exc
    return {
        "country_code": request.country_code,
        "predicted_inflation": round(prediction, 3),
        "model": "ridge_regression",
    }
