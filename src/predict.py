"""
src/predict.py
--------------
Inference for the Kaggle credit card fraud dataset.
Handles single transactions and batch CSV prediction.
"""

import os
import sys
import yaml
import joblib
import numpy as np
import pandas as pd

with open("config/config.yaml", "r") as f:
    config = yaml.safe_load(f)

MODEL_PATH  = config["model"]["save_path"]
SCALER_PATH = config["model"]["scaler_path"]
THRESHOLD   = config["evaluation"]["threshold"]


def load_artifacts():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run src/train_model.py first."
        )
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mirror training feature engineering exactly."""
    df = df.copy()
    df["Amount_log"] = np.log1p(df["Amount"])

    # If Time column exists, derive Hour
    if "Time" in df.columns:
        df["Hour"] = (df["Time"] // 3600) % 24
        df = df.drop(columns=["Time"])
    elif "Hour" not in df.columns:
        df["Hour"] = 12  # safe default if Time not available

    df["is_night"] = df["Hour"].apply(lambda h: 1 if (h >= 23 or h <= 5) else 0)
    return df


def preprocess_for_inference(df: pd.DataFrame, scaler) -> pd.DataFrame:
    """Apply feature engineering and scaling using the saved scaler."""
    from feature_engineering import get_features_to_scale

    df = add_engineered_features(df)

    scale_cols = [c for c in get_features_to_scale() if c in df.columns]
    df[scale_cols] = scaler.transform(df[scale_cols])

    return df


def predict_single(transaction: dict, threshold: float = None) -> dict:
    """
    Predict fraud for a single transaction.

    Args:
        transaction: dict with V1-V28 + Amount (and optionally Time)
        threshold: override default decision threshold

    Returns:
        dict with is_fraud, fraud_probability, risk_level
    """
    threshold = threshold or THRESHOLD
    model, scaler = load_artifacts()

    df = pd.DataFrame([transaction])
    X  = preprocess_for_inference(df, scaler)

    # Drop Class column if accidentally included
    X = X.drop(columns=["Class"], errors="ignore")

    fraud_proba = model.predict_proba(X)[0][1]
    is_fraud    = int(fraud_proba >= threshold)

    risk_level = (
        "HIGH"   if fraud_proba >= 0.7 else
        "MEDIUM" if fraud_proba >= 0.4 else
        "LOW"
    )

    return {
        "is_fraud":          is_fraud,
        "fraud_probability": round(float(fraud_proba), 4),
        "risk_level":        risk_level,
        "threshold_used":    threshold,
    }


def predict_batch(input_path: str, output_path: str, threshold: float = None):
    """Batch prediction from CSV. Saves results CSV with predictions appended."""
    threshold = threshold or THRESHOLD
    model, scaler = load_artifacts()

    df_input = pd.read_csv(input_path)
    print(f"[batch] Loaded {len(df_input):,} transactions")

    X = preprocess_for_inference(df_input.copy(), scaler)
    X = X.drop(columns=["Class"], errors="ignore")

    proba       = model.predict_proba(X)[:, 1]
    predictions = (proba >= threshold).astype(int)

    df_input["fraud_probability"] = proba.round(4)
    df_input["predicted_fraud"]   = predictions
    df_input["risk_level"]        = pd.cut(
        proba,
        bins=[-0.01, 0.4, 0.7, 1.01],
        labels=["LOW", "MEDIUM", "HIGH"]
    )

    df_input.to_csv(output_path, index=False)
    print(f"[batch] Saved → {output_path}")
    print(f"[batch] Flagged: {predictions.sum()} / {len(predictions)} ({predictions.mean()*100:.2f}%)")
    return df_input


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))

    # Test with a sample row (zeros = not meaningful, just for smoke test)
    test_txn = {f"V{i}": 0.0 for i in range(1, 29)}
    test_txn["Amount"] = 100.0
    test_txn["Time"]   = 50000.0

    result = predict_single(test_txn)
    print("\n📍 Prediction Result:")
    for k, v in result.items():
        print(f"   {k:<25} : {v}")
