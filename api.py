"""Enterprise REST API for Credit Card Fraud Detection.

Provides low-latency endpoints for real-time and batch transaction scoring,
risk tier categorization, and Two-Level Explainable AI (SHAP) attributions.
"""
import io
import logging
import math
import os
import secrets
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.models.features import get_raw_feature_names
from src.models.inference import load_artifacts, predict, get_risk_tier
from src.models.explainer import (
    init_explainers,
    get_meta_shap_explanation,
    get_shap_explanation,
    get_top_drivers,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("fraud_api")

MODELS_DIR = os.getenv("MODELS_DIR", "results/models")
MAX_CSV_ROWS = int(os.getenv("MAX_CSV_ROWS", "50000"))
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "5000"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))

# Global artifacts and explainer state
ART = None
EXPLAINERS = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ART, EXPLAINERS
    ART = load_artifacts(MODELS_DIR)
    if ART is not None:
        EXPLAINERS = init_explainers(ART)
        logger.info("Loaded model artifacts from %s (%d features)", MODELS_DIR, len(ART["feature_names"]))
    else:
        logger.warning("Model artifacts missing in %s", MODELS_DIR)
    yield


app = FastAPI(
    title="AI Credit Card Fraud Detection Using Hybrid Ensemble Model",
    description="Low-latency neural-stacking ensemble API (1D-CNN, Bi-LSTM, Transformer, XGBoost) for real-time transaction scoring.",
    version="2.4.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")):
    """Enforces optional X-API-Key authentication when API_KEY environment variable is set."""
    expected = os.getenv("API_KEY", "").strip()
    if expected and (not x_api_key or not secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


# ----------------------------------------------------------------------------
# Pydantic Schemas
# ----------------------------------------------------------------------------
class SingleTransactionRequest(BaseModel):
    Time: float = Field(default=0.0, ge=0.0, description="Seconds elapsed since first transaction")
    Amount: float = Field(default=0.0, ge=0.0, description="Transaction monetary value ($)")
    features: Optional[Dict[str, float]] = Field(
        default=None,
        description="Optional dictionary containing V1 to V28. Any omitted feature defaults to 0.0"
    )

    @field_validator("Time", "Amount")
    @classmethod
    def check_finite_scalar(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Value must be finite (not NaN or Inf)")
        return v

    @field_validator("features")
    @classmethod
    def check_finite_features(cls, feats: Optional[Dict[str, float]]) -> Optional[Dict[str, float]]:
        if feats is not None:
            for k, v in feats.items():
                if not math.isfinite(v):
                    raise ValueError(f"Feature '{k}' must be finite (not NaN or Inf)")
        return feats

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "Time": 406.0,
                "Amount": 149.50,
                "features": {
                    "V1": -2.31, "V2": 1.95, "V3": -1.61, "V4": 3.99,
                    "V14": -4.28, "V10": -2.77, "V12": -2.89
                }
            }
        }
    )


class PredictionResult(BaseModel):
    is_fraud: bool
    ensemble_probability: float
    risk_tier: str
    decision_threshold: float
    base_learners: Dict[str, float]
    processing_time_ms: float
    explanation: Optional[Dict[str, Any]] = None


class BatchPredictionRequest(BaseModel):
    transactions: List[SingleTransactionRequest] = Field(min_length=1, max_length=MAX_BATCH_SIZE)
    threshold: float = Field(default=0.50, ge=0.01, le=0.99)


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    calibrated: bool
    version: str
    feature_count: int


# ----------------------------------------------------------------------------
# Helper function
# ----------------------------------------------------------------------------
def _build_row_dict(req: SingleTransactionRequest, raw_feature_names: List[str]) -> Dict[str, float]:
    row = {f: 0.0 for f in raw_feature_names}
    row["Time"] = float(req.Time)
    row["Amount"] = float(req.Amount)
    if req.features:
        for k, v in req.features.items():
            if k in row:
                row[k] = float(v)
    return row


# ----------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    """Redirect root path to interactive Swagger documentation."""
    return RedirectResponse(url="/docs")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Silence browser favicon requests."""
    return Response(status_code=204)


@app.get("/health", response_model=HealthResponse, tags=["Diagnostics"])
def health_check():
    """System diagnostic health check."""
    loaded = ART is not None
    f_count = len(ART["feature_names"]) if loaded else 0
    calibrated = bool(ART and ART.get("calibrators"))
    return {
        "status": "healthy" if loaded else "degraded (models missing)",
        "models_loaded": loaded,
        "calibrated": calibrated,
        "version": "2.4.0",
        "feature_count": f_count,
    }


@app.get("/models/info", tags=["Diagnostics"], dependencies=[Depends(verify_api_key)])
def model_info():
    """Returns ensemble architecture details and input feature schema."""
    if ART is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return {
        "ensemble_type": "Hybrid 2-Stage Stacking",
        "calibrated": bool(ART.get("calibrators")),
        "base_learners": ["1D-CNN", "Bi-LSTM", "Transformer", "XGBoost (Raw)"],
        "meta_learner": "XGBoost Meta Classifier",
        "feature_count": len(ART["feature_names"]),
        "feature_names": ART["feature_names"],
        "raw_input_features": get_raw_feature_names(ART["feature_names"]),
    }


@app.post("/predict", response_model=PredictionResult, tags=["Scoring"], dependencies=[Depends(verify_api_key)])
def predict_single(
    payload: SingleTransactionRequest,
    threshold: float = Query(0.50, ge=0.01, le=0.99, description="Decision threshold"),
    explain: bool = Query(False, description="Whether to include Two-Level SHAP attribution factors")
):
    """Scores a single credit card transaction in real time."""
    if ART is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded")

    t_start = time.perf_counter()
    raw_names = get_raw_feature_names(ART["feature_names"])
    row_dict = _build_row_dict(payload, raw_names)
    row_df = pd.DataFrame([row_dict])

    try:
        preds = predict(ART, row_df).iloc[0]
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))

    ens_prob = float(preds["Ensemble"])
    is_fraud = ens_prob >= threshold
    tier, _, _ = get_risk_tier(ens_prob, threshold)

    base_probs_dict = {
        "1D-CNN": float(preds["1D-CNN"]),
        "Bi-LSTM": float(preds["Bi-LSTM"]),
        "Transformer": float(preds["Transformer"]),
        "XGBoost (Raw)": float(preds["XGBoost (Raw)"]),
    }

    explanation = None
    if explain and EXPLAINERS is not None:
        meta_contribs = get_meta_shap_explanation(EXPLAINERS["meta"], base_probs_dict)
        shap_vals, _ = get_shap_explanation(EXPLAINERS["base"], ART["scaler"], row_dict, ART["feature_names"])
        feature_drivers = get_top_drivers(shap_vals, ART["feature_names"], row_dict, top_k=3)
        explanation = {
            "model_contributions": meta_contribs,
            "risk_drivers": feature_drivers["risk_drivers"],
            "mitigating_factors": feature_drivers["mitigating_factors"],
        }

    latency_ms = (time.perf_counter() - t_start) * 1000.0

    return {
        "is_fraud": is_fraud,
        "ensemble_probability": round(ens_prob, 5),
        "risk_tier": tier,
        "decision_threshold": threshold,
        "base_learners": {
            "1D-CNN": round(base_probs_dict["1D-CNN"], 5),
            "Bi-LSTM": round(base_probs_dict["Bi-LSTM"], 5),
            "Transformer": round(base_probs_dict["Transformer"], 5),
            "XGBoost_Raw": round(base_probs_dict["XGBoost (Raw)"], 5),
        },
        "processing_time_ms": round(latency_ms, 2),
        "explanation": explanation,
    }


@app.post("/predict/batch", tags=["Scoring"], dependencies=[Depends(verify_api_key)])
def predict_batch(payload: BatchPredictionRequest):
    """Evaluates a batch of transactions and returns summary statistics and flags."""
    if ART is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded")

    t_start = time.perf_counter()
    raw_names = get_raw_feature_names(ART["feature_names"])
    rows = [_build_row_dict(tx, raw_names) for tx in payload.transactions]
    batch_df = pd.DataFrame(rows)

    try:
        preds_df = predict(ART, batch_df)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))

    results = []
    threshold = payload.threshold
    flagged_count = 0

    for i in range(len(preds_df)):
        ens_prob = float(preds_df.iloc[i]["Ensemble"])
        is_fraud = ens_prob >= threshold
        if is_fraud:
            flagged_count += 1
        tier, _, _ = get_risk_tier(ens_prob, threshold)
        results.append({
            "index": i,
            "is_fraud": is_fraud,
            "ensemble_probability": round(ens_prob, 5),
            "risk_tier": tier,
            "1D-CNN": round(float(preds_df.iloc[i]["1D-CNN"]), 5),
            "Bi-LSTM": round(float(preds_df.iloc[i]["Bi-LSTM"]), 5),
            "Transformer": round(float(preds_df.iloc[i]["Transformer"]), 5),
            "XGBoost_Raw": round(float(preds_df.iloc[i]["XGBoost (Raw)"]), 5),
        })

    total_latency_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "total_audited": len(results),
        "flagged_frauds": flagged_count,
        "fraud_rate": round(flagged_count / max(len(results), 1), 4),
        "total_latency_ms": round(total_latency_ms, 2),
        "avg_latency_per_tx_ms": round(total_latency_ms / max(len(results), 1), 3),
        "results": results,
    }


@app.post("/predict/upload-csv", tags=["Scoring"], dependencies=[Depends(verify_api_key)])
async def predict_upload_csv(
    file: UploadFile = File(...),
    threshold: float = Query(0.50, ge=0.01, le=0.99),
    include_rows: bool = Query(False, description="Include scored row records in response"),
    flagged_only: bool = Query(False, description="When include_rows=true, return only flagged rows"),
):
    """Accepts a CSV file of transactions, scores each row, and returns summary and optional scored rows."""
    if ART is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded")

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded CSV exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
        )

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV file: {str(e)}")

    if len(df) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains no transaction rows")
    if len(df) > MAX_CSV_ROWS:
        raise HTTPException(
            status_code=413,
            detail=f"CSV contains {len(df)} rows, exceeding MAX_CSV_ROWS={MAX_CSV_ROWS}",
        )

    raw_names = get_raw_feature_names(ART["feature_names"])
    missing = [c for c in raw_names if c not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"CSV missing required feature columns: {missing[:5]} (total {len(missing)} missing)"
        )

    t_start = time.perf_counter()
    try:
        preds_df = predict(ART, df)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))

    ens_probs = preds_df["Ensemble"].values
    flagged = ens_probs >= threshold
    latency_ms = (time.perf_counter() - t_start) * 1000.0

    response_payload: Dict[str, Any] = {
        "filename": file.filename,
        "rows_scored": len(df),
        "flagged_count": int(flagged.sum()),
        "fraud_rate": round(float(flagged.sum() / len(df)), 4),
        "processing_time_ms": round(latency_ms, 2),
        "top_high_risk_indices": np.argsort(ens_probs)[::-1][:10].tolist(),
    }

    if include_rows:
        rows_out = []
        for idx in range(len(df)):
            is_f = bool(flagged[idx])
            if flagged_only and not is_f:
                continue
            prob = float(ens_probs[idx])
            tier, _, _ = get_risk_tier(prob, threshold)
            rows_out.append({
                "index": idx,
                "is_fraud": is_f,
                "ensemble_probability": round(prob, 5),
                "risk_tier": tier,
            })
        response_payload["rows"] = rows_out

    return response_payload
