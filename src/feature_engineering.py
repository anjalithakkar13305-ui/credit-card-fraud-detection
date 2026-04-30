"""
src/feature_engineering.py
---------------------------
Feature engineering for the Kaggle credit card fraud dataset.

The dataset already has V1-V28 (PCA features) + Amount + Time.
We add a small number of interpretable derived features on top.

NOTE: V1-V28 are not interpretable by design (privacy). Feature
importance plots will show V-features — that is expected and honest.
"""

import numpy as np
import pandas as pd
import yaml

with open("config/config.yaml", "r") as f:
    config = yaml.safe_load(f)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features on top of the Kaggle dataset columns.
    Call this BEFORE preprocessing.
    """
    df = df.copy()

    # 1. Log-transform Amount to reduce heavy right skew
    df["Amount_log"] = np.log1p(df["Amount"])

    # 2. Hour of day from Time (seconds elapsed since first transaction)
    #    Not a true timestamp, but captures intra-day cycle signal
    df["Hour"] = (df["Time"] // 3600) % 24

    # 3. Is the transaction in a high-fraud hour window?
    #    (Late night: 11pm-5am based on EDA)
    df["is_night"] = df["Hour"].apply(lambda h: 1 if (h >= 23 or h <= 5) else 0)

    new_features = ["Amount_log", "Hour", "is_night"]
    print(f"[feature_engineering] Added {len(new_features)} features: {new_features}")
    print(f"[feature_engineering] DataFrame shape: {df.shape}")
    return df


def get_numeric_features() -> list:
    """All numeric features used in training (PCA + engineered)."""
    v_features = [f"V{i}" for i in range(1, 29)]
    return v_features + ["Amount", "Amount_log", "Hour", "is_night"]


def get_features_to_scale() -> list:
    """
    Only scale non-PCA features — V1-V28 are already standardized
    from the PCA transformation. Scaling them again is harmless but
    unnecessary. Amount and derived features need scaling.
    """
    return ["Amount", "Amount_log", "Hour"]


if __name__ == "__main__":
    # Quick smoke test with dummy data matching Kaggle schema
    sample = pd.DataFrame({
        **{f"V{i}": [np.random.randn()] for i in range(1, 29)},
        "Time":   [50000.0],
        "Amount": [149.62],
        "Class":  [0],
    })
    result = engineer_features(sample)
    print("\nEngineered sample:")
    print(result[["Amount", "Amount_log", "Hour", "is_night"]].T)
