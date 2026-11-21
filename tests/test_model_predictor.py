"""
Unit tests for Machine Learning Predictive Engine
Following TDD workflow.
"""

import pytest
import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.predictor import LiquidityPredictiveModel

@pytest.fixture
def sample_labeled_dataset():
    """Generates synthetic labeled event dataset."""
    np.random.seed(42)
    n = 200
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    
    # Feature distribution reflecting our empirical findings:
    # Sweeps (label 1) have lower approach velocity and lower candle body ratio
    labels = np.random.choice([1, 2], size=n)
    
    velocity = np.where(labels == 1, np.random.normal(0.12, 0.05, n), np.random.normal(0.40, 0.08, n))
    body_ratio = np.where(labels == 1, np.random.normal(0.45, 0.05, n), np.random.normal(0.55, 0.06, n))
    rsi = np.where(labels == 1, np.random.normal(54.0, 5.0, n), np.random.normal(59.0, 5.0, n))
    
    df = pd.DataFrame({
        "approach_velocity_3b": velocity,
        "candle_body_ratio": body_ratio,
        "pre_event_rsi": rsi,
        "outcome_label": labels
    }, index=dates)
    df.index.name = "timestamp"
    return df

def test_model_train_and_predict_probability(sample_labeled_dataset):
    model = LiquidityPredictiveModel(feature_cols=["approach_velocity_3b", "candle_body_ratio", "pre_event_rsi"])
    
    # Train on first 150, evaluate on last 50 (chronological split)
    train_df = sample_labeled_dataset.iloc[:150]
    test_df = sample_labeled_dataset.iloc[150:]
    
    metrics = model.train(train_df, val_df=test_df)
    assert "roc_auc" in metrics
    assert metrics["roc_auc"] > 0.60
    
    # Predict probabilities on a test sample
    sample_feat = test_df.iloc[[0]][["approach_velocity_3b", "candle_body_ratio", "pre_event_rsi"]]
    pred = model.predict_probabilities(sample_feat)
    
    assert "p_sweep" in pred
    assert "p_run" in pred
    assert 0.0 <= pred["p_sweep"].iloc[0] <= 1.0
    assert 0.0 <= pred["p_run"].iloc[0] <= 1.0
    assert np.isclose(pred["p_sweep"].iloc[0] + pred["p_run"].iloc[0], 1.0)
