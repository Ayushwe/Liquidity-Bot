"""
Unit tests for Pre-Event Multi-Timeframe Feature Extraction
Following TDD workflow.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features.pre_event_features import PreEventFeatureExtractor

@pytest.fixture
def sample_market_series():
    """Generates synthetic 5M data with realistic variation."""
    n = 100
    dates = pd.date_range("2023-01-01 08:00", periods=n, freq="5min")
    close = 1800.0 + np.cumsum(np.random.normal(0, 0.5, n))
    high = close + np.random.uniform(0.2, 1.5, n)
    low = close - np.random.uniform(0.2, 1.5, n)
    open_p = close + np.random.normal(0, 0.3, n)
    volume = np.random.uniform(100, 1000, n)

    df = pd.DataFrame({
        "open": open_p,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume
    }, index=dates)
    df.index.name = "Datetime"
    return df

def test_feature_extractor_computes_compression_and_approach(sample_market_series):
    extractor = PreEventFeatureExtractor()
    features_df = extractor.extract_features(sample_market_series)
    
    # Verify core feature columns exist
    expected_cols = [
        "atr_compression_ratio",
        "bollinger_bandwidth",
        "approach_velocity_3b",
        "pre_event_rsi",
        "pre_event_volume_ratio",
        "candle_body_ratio"
    ]
    for col in expected_cols:
        assert col in features_df.columns, f"Missing feature: {col}"
        
    # Check that there are no NaNs in the calculated tail
    assert not features_df.iloc[-10:][expected_cols].isnull().any().any()
