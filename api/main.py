"""
api/main.py
-----------
FastAPI backend for the Fraud Detection System.
Accepts V1-V28 + Amount (Kaggle dataset schema).

Endpoints:
  GET  /              — Root info
  GET  /health        — Health check
  POST /predict       — Single transaction
  POST /predict/batch — Batch transactions

Run with:
  uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import sys
import yaml
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

with open(ROOT / "config" / "config.yaml", "r") as f:
    config = yaml.safe_load(f)

app = FastAPI(
    title=config["api"]["title"],
    version=config["api"]["version"],
    description="Credit card fraud detection. Input: V1-V28 PCA features + Amount.",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_model  = None
_scaler = None


def get_artifacts():
    global _model, _scaler
    if _model is None:
        model_path  = ROOT / config["model"]["save_path"]
        scaler_path = ROOT / config["model"]["scaler_path"]

        if not model_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Model not trained. Run src/train_model.py first."
            )
        _model  = joblib.load(model_path)
        _scaler = joblib.load(scaler_path)
    return _model, _scaler


# ─────────────────────────────────────────────────────────────
# Schemas — Kaggle dataset uses V1-V28 + Amount
# ─────────────────────────────────────────────────────────────
class TransactionInput(BaseModel):
    V1:  float; V2:  float; V3:  float; V4:  float
    V5:  float; V6:  float; V7:  float; V8:  float
    V9:  float; V10: float; V11: float; V12: float
    V13: float; V14: float; V15: float; V16: float
    V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float
    V25: float; V26: float; V27: float; V28: float
    Amount: float = Field(..., gt=0, description="Transaction amount in USD")
    Time:   Optional[float] = Field(None, description="Seconds since first transaction (optional)")
    threshold: Optional[float] = Field(None, ge=0.01, le=0.99)

    class Config:
        json_schema_extra = {
            "example": {
                "V1": -1.36, "V2": -0.07, "V3": 2.53, "V4": 1.38,
                "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10,
                "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62,
                "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47,
                "V17": 0.21, "V18": 0.02, "V19": 0.40, "V20": 0.25,
                "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07,
                "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02,
                "Amount": 149.62
            }
        }


class PredictionResponse(BaseModel):
    is_fraud:          int
    fraud_probability: float
    risk_level:        str
    threshold_used:    float
    timestamp:         str
    model_version:     str


class BatchTransactionInput(BaseModel):
    transactions: List[TransactionInput]


class BatchPredictionResponse(BaseModel):
    total:         int
    flagged_fraud: int
    results:       List[PredictionResponse]


# ─────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────
def run_inference(df: pd.DataFrame, model, scaler, threshold: float):
    from feature_engineering import get_features_to_scale

    # Feature engineering
    df["Amount_log"] = np.log1p(df["Amount"])
    if "Time" in df.columns:
        df["Hour"] = (df["Time"] // 3600) % 24
        df = df.drop(columns=["Time"])
    else:
        df["Hour"] = 12
    df["is_night"] = df["Hour"].apply(lambda h: 1 if (h >= 23 or h <= 5) else 0)

    # Scale
    scale_cols = [c for c in get_features_to_scale() if c in df.columns]
    df[scale_cols] = scaler.transform(df[scale_cols])

    return model.predict_proba(df)[:, 1]


def build_response(fraud_proba: float, threshold: float) -> PredictionResponse:
    is_fraud   = int(fraud_proba >= threshold)
    risk_level = "HIGH" if fraud_proba >= 0.7 else "MEDIUM" if fraud_proba >= 0.4 else "LOW"
    return PredictionResponse(
        is_fraud=is_fraud,
        fraud_probability=round(float(fraud_proba), 4),
        risk_level=risk_level,
        threshold_used=threshold,
        timestamp=datetime.utcnow().isoformat() + "Z",
        model_version=config["project"]["version"],
    )


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────
@app.get("/", tags=["Info"])
def root():
    return {
        "service":     config["project"]["name"],
        "version":     config["project"]["version"],
        "description": config["project"]["description"],
        "docs":        "/docs",
    }


@app.get("/health", tags=["Info"])
def health_check():
    try:
        model, _ = get_artifacts()
        return {
            "status":    "healthy",
            "model":     type(model).__name__,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
    except HTTPException as e:
        return JSONResponse(status_code=503, content={"status": "unhealthy", "detail": e.detail})


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_single(txn: TransactionInput):
    model, scaler = get_artifacts()
    threshold = txn.threshold or config["evaluation"]["threshold"]
    df = pd.DataFrame([txn.dict(exclude={"threshold"})])

    try:
        proba = run_inference(df, model, scaler, threshold)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Inference error: {e}")

    return build_response(proba[0], threshold)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(payload: BatchTransactionInput):
    model, scaler = get_artifacts()
    threshold = config["evaluation"]["threshold"]
    records = [t.dict(exclude={"threshold"}) for t in payload.transactions]
    df = pd.DataFrame(records)

    try:
        probas = run_inference(df, model, scaler, threshold)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Batch inference error: {e}")

    results = [build_response(p, threshold) for p in probas]
    return BatchPredictionResponse(
        total=len(results),
        flagged_fraud=sum(r.is_fraud for r in results),
        results=results,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=config["api"]["host"], port=config["api"]["port"], reload=True)
