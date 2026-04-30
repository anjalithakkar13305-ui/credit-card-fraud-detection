"""
tests/test_feature_engineering.py
----------------------------------
Unit tests for feature_engineering.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest
from feature_engineering import engineer_features, get_numeric_features, get_features_to_scale


def make_sample_row(**kwargs):
    """Build a minimal valid transaction row."""
    defaults = {
        **{f"V{i}": 0.0 for i in range(1, 29)},
        "Time":   50000.0,
        "Amount": 100.0,
        "Class":  0,
    }
    defaults.update(kwargs)
    return pd.DataFrame([defaults])


class TestEngineerFeatures:

    def test_amount_log_added(self):
        df = engineer_features(make_sample_row(Amount=100.0))
        assert "Amount_log" in df.columns

    def test_amount_log_value(self):
        df = engineer_features(make_sample_row(Amount=100.0))
        assert abs(df["Amount_log"].iloc[0] - np.log1p(100.0)) < 1e-6

    def test_hour_derived_from_time(self):
        # Time=3600 → 1 hour
        df = engineer_features(make_sample_row(Time=3600.0))
        assert df["Hour"].iloc[0] == 1

    def test_hour_wraps_at_24(self):
        # Time=86400 = exactly 24 hours → Hour should be 0
        df = engineer_features(make_sample_row(Time=86400.0))
        assert df["Hour"].iloc[0] == 0

    def test_is_night_true_at_2am(self):
        # 2am = 2 * 3600 = 7200 seconds
        df = engineer_features(make_sample_row(Time=7200.0))
        assert df["is_night"].iloc[0] == 1

    def test_is_night_false_at_noon(self):
        # 12pm = 12 * 3600 = 43200 seconds
        df = engineer_features(make_sample_row(Time=43200.0))
        assert df["is_night"].iloc[0] == 0

    def test_is_night_true_at_11pm(self):
        # 11pm = 23 * 3600 = 82800 seconds
        df = engineer_features(make_sample_row(Time=82800.0))
        assert df["is_night"].iloc[0] == 1

    def test_zero_amount_log(self):
        """log1p(0) = 0 — not undefined."""
        df = engineer_features(make_sample_row(Amount=0.0))
        assert df["Amount_log"].iloc[0] == 0.0

    def test_output_shape(self):
        """Should add 3 new columns."""
        df_in = make_sample_row()
        df_out = engineer_features(df_in)
        assert df_out.shape[1] == df_in.shape[1] + 3

    def test_does_not_modify_original(self):
        """engineer_features should not mutate input."""
        df_in = make_sample_row()
        cols_before = set(df_in.columns)
        engineer_features(df_in)
        assert set(df_in.columns) == cols_before


class TestGetFeatureLists:

    def test_numeric_features_length(self):
        feats = get_numeric_features()
        # 28 V-features + Amount + Amount_log + Hour + is_night = 32
        assert len(feats) == 32

    def test_v_features_all_present(self):
        feats = get_numeric_features()
        for i in range(1, 29):
            assert f"V{i}" in feats

    def test_features_to_scale_subset(self):
        scale_feats = get_features_to_scale()
        # Should NOT include V1-V28 (already PCA-scaled)
        for i in range(1, 29):
            assert f"V{i}" not in scale_feats
        assert "Amount" in scale_feats
