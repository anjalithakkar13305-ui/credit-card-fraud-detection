"""
tests/test_preprocessing.py
----------------------------
Unit tests for data_preprocessing.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler
from data_preprocessing import handle_missing, scale_features


def make_dataset(n=200, fraud_ratio=0.1):
    """Create a minimal valid dataset matching Kaggle schema."""
    np.random.seed(42)
    n_fraud = int(n * fraud_ratio)
    n_legit = n - n_fraud

    rows = []
    for label in [0] * n_legit + [1] * n_fraud:
        row = {f"V{i}": np.random.randn() for i in range(1, 29)}
        row["Amount"]     = np.random.uniform(1, 500)
        row["Amount_log"] = np.log1p(row["Amount"])
        row["Hour"]       = np.random.randint(0, 24)
        row["is_night"]   = 1 if row["Hour"] >= 23 or row["Hour"] <= 5 else 0
        row["Class"]      = label
        rows.append(row)

    return pd.DataFrame(rows)


class TestHandleMissing:

    def test_no_change_when_no_missing(self):
        df = make_dataset(100)
        result = handle_missing(df)
        assert result.isnull().sum().sum() == 0

    def test_fills_missing_numeric(self):
        df = make_dataset(100)
        df.loc[0, "Amount"] = np.nan
        df.loc[1, "V1"]     = np.nan
        result = handle_missing(df)
        assert result.isnull().sum().sum() == 0

    def test_preserves_shape(self):
        df = make_dataset(100)
        df.loc[5, "Amount"] = np.nan
        result = handle_missing(df)
        assert result.shape == df.shape


class TestScaleFeatures:

    def test_scale_cols_are_standardized(self):
        """After scaling, Amount column should have ~mean=0, std=1."""
        df = make_dataset(500)
        X = df.drop(columns=["Class"])
        X_train = X.iloc[:400].copy()
        X_test  = X.iloc[400:].copy()

        X_train_s, X_test_s, scaler = scale_features(X_train, X_test, fit=True)

        amount_mean = X_train_s["Amount"].mean()
        amount_std  = X_train_s["Amount"].std()

        assert abs(amount_mean) < 0.1, f"Expected mean ~0, got {amount_mean:.4f}"
        assert abs(amount_std - 1.0) < 0.1, f"Expected std ~1, got {amount_std:.4f}"

    def test_v_features_not_rescaled(self):
        """V1-V28 should NOT be in the scaled columns — they're already PCA-scaled."""
        df = make_dataset(200)
        X = df.drop(columns=["Class"])
        X_train = X.iloc[:160].copy()
        X_test  = X.iloc[160:].copy()

        v1_before = X_train["V1"].copy()
        scale_features(X_train, X_test, fit=True)
        # V1 should be unchanged
        pd.testing.assert_series_equal(X_train["V1"], v1_before, check_names=False)

    def test_test_set_uses_train_scaler(self):
        """Scaler fitted on train — test set must use the same parameters (no leakage)."""
        df = make_dataset(200)
        X = df.drop(columns=["Class"])
        X_train = X.iloc[:160].copy()
        X_test  = X.iloc[160:].copy()

        _, _, scaler = scale_features(X_train, X_test, fit=True)

        # Scaler mean should match training Amount mean (not test)
        train_mean = df.iloc[:160]["Amount"].mean()
        assert abs(scaler.mean_[0] - train_mean) < 1.0  # close match

    def test_returns_scaler_object(self):
        df = make_dataset(200)
        X = df.drop(columns=["Class"])
        X_train = X.iloc[:160].copy()
        X_test  = X.iloc[160:].copy()
        _, _, scaler = scale_features(X_train, X_test, fit=True)
        assert isinstance(scaler, StandardScaler)
