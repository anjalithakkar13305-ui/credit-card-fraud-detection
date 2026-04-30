"""
tests/test_predict.py
----------------------
Unit tests for predict.py inference helpers.
Tests feature engineering and preprocessing without requiring a trained model.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch
from predict import add_engineered_features, preprocess_for_inference


def make_transaction(**kwargs):
    """Minimal transaction dict."""
    txn = {f"V{i}": 0.0 for i in range(1, 29)}
    txn["Amount"] = 100.0
    txn.update(kwargs)
    return txn


def make_mock_scaler(n_features=3):
    """Return a mock scaler that passes data through unchanged."""
    scaler = MagicMock()
    scaler.transform = lambda X: X
    scaler.feature_names_in_ = ["Amount", "Amount_log", "Hour"]
    return scaler


class TestAddEngineeredFeatures:

    def test_amount_log_computed(self):
        df = pd.DataFrame([make_transaction(Amount=100.0)])
        result = add_engineered_features(df)
        assert "Amount_log" in result.columns
        assert abs(result["Amount_log"].iloc[0] - np.log1p(100.0)) < 1e-6

    def test_hour_from_time(self):
        df = pd.DataFrame([make_transaction(Amount=50.0, Time=7200.0)])  # 2am
        result = add_engineered_features(df)
        assert "Hour" in result.columns
        assert result["Hour"].iloc[0] == 2

    def test_time_column_dropped(self):
        df = pd.DataFrame([make_transaction(Amount=50.0, Time=7200.0)])
        result = add_engineered_features(df)
        assert "Time" not in result.columns

    def test_default_hour_when_no_time(self):
        """If Time not present, Hour should default to 12 (noon)."""
        df = pd.DataFrame([make_transaction(Amount=50.0)])
        result = add_engineered_features(df)
        assert result["Hour"].iloc[0] == 12

    def test_is_night_flag(self):
        # 2am → night
        df_night = pd.DataFrame([make_transaction(Amount=50.0, Time=7200.0)])
        result = add_engineered_features(df_night)
        assert result["is_night"].iloc[0] == 1

        # Noon → not night
        df_day = pd.DataFrame([make_transaction(Amount=50.0, Time=43200.0)])
        result = add_engineered_features(df_day)
        assert result["is_night"].iloc[0] == 0

    def test_does_not_modify_input(self):
        df = pd.DataFrame([make_transaction(Amount=100.0, Time=50000.0)])
        cols_before = set(df.columns)
        add_engineered_features(df)
        assert set(df.columns) == cols_before


class TestPreprocessForInference:

    def test_output_has_no_class_column(self):
        """Class column should be dropped if accidentally present."""
        txn = make_transaction(Amount=100.0)
        txn["Class"] = 0
        df = pd.DataFrame([txn])
        scaler = make_mock_scaler()

        result = preprocess_for_inference(df, scaler)
        assert "Class" not in result.columns

    def test_output_is_dataframe(self):
        df = pd.DataFrame([make_transaction(Amount=100.0)])
        scaler = make_mock_scaler()
        result = preprocess_for_inference(df, scaler)
        assert isinstance(result, pd.DataFrame)

    def test_no_missing_values_in_output(self):
        txn = make_transaction(Amount=100.0, Time=50000.0)
        df = pd.DataFrame([txn])
        scaler = make_mock_scaler()
        result = preprocess_for_inference(df, scaler)
        assert result.isnull().sum().sum() == 0


class TestPredictSingleIntegration:
    """
    Integration tests that mock the model artifacts.
    These verify the full predict_single() flow without disk I/O.
    """

    def _make_mock_model(self, fraud_proba=0.8):
        model = MagicMock()
        model.predict_proba = MagicMock(return_value=np.array([[1 - fraud_proba, fraud_proba]]))
        return model

    @patch("predict.load_artifacts")
    def test_high_probability_flagged_as_fraud(self, mock_load):
        mock_load.return_value = (self._make_mock_model(0.9), make_mock_scaler())
        from predict import predict_single
        result = predict_single(make_transaction(Amount=500.0), threshold=0.5)
        assert result["is_fraud"] == 1
        assert result["risk_level"] == "HIGH"

    @patch("predict.load_artifacts")
    def test_low_probability_not_fraud(self, mock_load):
        mock_load.return_value = (self._make_mock_model(0.1), make_mock_scaler())
        from predict import predict_single
        result = predict_single(make_transaction(Amount=20.0), threshold=0.5)
        assert result["is_fraud"] == 0
        assert result["risk_level"] == "LOW"

    @patch("predict.load_artifacts")
    def test_threshold_respected(self, mock_load):
        """At probability=0.6, threshold=0.7 should NOT flag as fraud."""
        mock_load.return_value = (self._make_mock_model(0.6), make_mock_scaler())
        from predict import predict_single
        result = predict_single(make_transaction(Amount=100.0), threshold=0.7)
        assert result["is_fraud"] == 0

    @patch("predict.load_artifacts")
    def test_response_keys_present(self, mock_load):
        mock_load.return_value = (self._make_mock_model(0.5), make_mock_scaler())
        from predict import predict_single
        result = predict_single(make_transaction(Amount=100.0))
        assert all(k in result for k in ["is_fraud", "fraud_probability", "risk_level", "threshold_used"])
