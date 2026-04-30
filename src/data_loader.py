"""
src/data_loader.py
------------------
Loads and validates the real Kaggle Credit Card Fraud Detection dataset.
Replaces generate_data.py — no synthetic data.

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
  - 284,807 transactions, 492 fraud (0.17% fraud rate)
  - Features V1-V28 are PCA-transformed
  - Amount and Time are raw

Download:
  kaggle datasets download -d mlg-ulb/creditcardfraud
  unzip creditcardfraud.zip -d data/
"""

import os
import pandas as pd
import numpy as np
import yaml

with open("config/config.yaml", "r") as f:
    config = yaml.safe_load(f)

DATASET_PATH = config["data"]["raw_path"]


def load_data(path: str = DATASET_PATH) -> pd.DataFrame:
    """
    Load the Kaggle credit card fraud CSV.
    Raises a clear error if the file is missing.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\n[ERROR] Dataset not found at: {path}\n\n"
            "Download it from Kaggle:\n"
            "  kaggle datasets download -d mlg-ulb/creditcardfraud\n"
            "  unzip creditcardfraud.zip -d data/\n"
            "Or place creditcard.csv manually in the data/ folder."
        )

    df = pd.read_csv(path)
    print(f"[load_data] Loaded {len(df):,} rows × {df.shape[1]} columns")
    _validate(df)
    return df


def _validate(df: pd.DataFrame):
    """Check dataset has expected columns and shape."""
    expected_cols = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount", "Class"]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"[ERROR] Missing expected columns: {missing}")

    fraud_count = df["Class"].sum()
    fraud_pct   = df["Class"].mean() * 100
    print(f"[load_data] Fraud transactions : {fraud_count:,} ({fraud_pct:.3f}%)")
    print(f"[load_data] Legit transactions : {len(df) - fraud_count:,}")
    print(f"[load_data] Missing values     : {df.isnull().sum().sum()}")


def get_feature_columns() -> dict:
    """Returns the feature groups for this dataset."""
    v_features = [f"V{i}" for i in range(1, 29)]
    return {
        "pca_features":  v_features,
        "raw_features":  ["Amount", "Time"],
        "target":        "Class",
    }


if __name__ == "__main__":
    df = load_data()
    print("\nSample:")
    print(df.head(3).T)
    print("\nClass distribution:")
    print(df["Class"].value_counts())
