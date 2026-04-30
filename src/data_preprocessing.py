"""
src/data_preprocessing.py
--------------------------
Preprocessing for the Kaggle credit card fraud dataset.

Key differences from the synthetic version:
  - No categorical features → no OneHotEncoder needed
  - Only Amount + derived features need scaling (V1-V28 are already PCA-scaled)
  - SMOTE ratio is lower because imbalance is more severe (0.17% fraud)
  - Stratified split is critical at this imbalance ratio
"""

import os
import numpy as np
import pandas as pd
import joblib
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE

with open("config/config.yaml", "r") as f:
    config = yaml.safe_load(f)

TARGET       = config["data"]["target_column"]
TEST_SIZE    = config["data"]["test_size"]
RANDOM_STATE = config["data"]["random_state"]
SMOTE_RATIO  = config["preprocessing"]["smote_sampling_strategy"]
SCALER_PATH  = config["model"]["scaler_path"]


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Median imputation for any missing numeric values."""
    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        print(f"[handle_missing] Imputing {missing_count} missing values with median")
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        imputer  = SimpleImputer(strategy="median")
        df[num_cols] = imputer.fit_transform(df[num_cols])
    else:
        print("[handle_missing] No missing values found")
    return df


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame,
                   scaler=None, fit: bool = True):
    """
    Scale only the non-PCA columns.
    V1-V28 are already standardized — scaling them again wastes compute
    and slightly distorts their distribution.
    """
    from feature_engineering import get_features_to_scale
    scale_cols = [c for c in get_features_to_scale() if c in X_train.columns]

    if fit:
        scaler = StandardScaler()
        X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
    else:
        X_train[scale_cols] = scaler.transform(X_train[scale_cols])

    X_test[scale_cols] = scaler.transform(X_test[scale_cols])
    print(f"[scale_features] Scaled columns: {scale_cols}")
    return X_train, X_test, scaler


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series):
    """
    SMOTE on training set only.
    With 0.17% fraud, we use a conservative ratio to avoid oversampling.
    """
    before = dict(y_train.value_counts())
    print(f"[smote] Class distribution before: {before}")

    smote = SMOTE(sampling_strategy=SMOTE_RATIO, random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    after = dict(pd.Series(y_res).value_counts())
    print(f"[smote] Class distribution after : {after}")
    return X_res, y_res


def preprocess_pipeline(df: pd.DataFrame, save_artifacts: bool = True):
    """
    Full preprocessing pipeline.
    Returns train/test splits ready for model training.
    """
    # Drop Time — raw seconds elapsed, noisy without true timestamp context
    # Hour (derived from Time) is already in the dataframe from feature_engineering
    df = df.drop(columns=["Time"], errors="ignore")

    df = handle_missing(df)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Stratified split — critical at 0.17% fraud rate
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"\n[split] Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"[split] Train fraud: {y_train.sum()} | Test fraud: {y_test.sum()}")

    X_train, X_test, scaler = scale_features(X_train, X_test, fit=True)
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    if save_artifacts:
        os.makedirs("models", exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)
        print(f"\n[artifacts] Scaler saved → {SCALER_PATH}")

    return X_train_res, X_test, y_train_res, y_test, scaler


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from data_loader import load_data
    from feature_engineering import engineer_features

    os.makedirs("data", exist_ok=True)
    df = load_data()
    df = engineer_features(df)

    X_train, X_test, y_train, y_test, scaler = preprocess_pipeline(df)

    print(f"\n✅ Preprocessing complete")
    print(f"   X_train shape : {X_train.shape}")
    print(f"   X_test shape  : {X_test.shape}")
