"""
Unit tests for Objective Empirical Event Detection & Labeling
Following TDD workflow.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.labeling.event_detector import ObjectiveEventLabeler

@pytest.fixture
def sample_sweep_and_run_series():
    """
    Constructs a controlled series with:
    1. A clear Upside SWEEP event (breaches resistance, then sharply dumps).
    2. A clear Upside RUN event (breaches resistance, and rallies strongly).
    """
    n = 60
    dates = pd.date_range("2023-01-01 00:00", periods=n, freq="5min")
    
    # Establish a resistance level at 1850.0 around index 10-20
    close = [1840.0] * n
    high = [1842.0] * n
    low = [1838.0] * n
    open_p = [1840.0] * n
    volume = [100.0] * n

    # Resistance peak at index 10
    high[10] = 1850.0
    close[10] = 1848.0
    
    # Event 1: At index 25, price breaches 1850.0 reaching 1852.0, but then plummets to 1830.0 (SWEEP)
    high[25] = 1852.0
    close[25] = 1849.0 # closes back below or reverses
    for i in range(26, 35):
        close[i] = 1835.0 - (i - 26)
        low[i] = close[i] - 1.0
        high[i] = close[i] + 1.0

    # Event 2: At index 45, price breaches 1850.0 reaching 1855.0, and continues to 1875.0 (RUN)
    high[45] = 1855.0
    close[45] = 1853.0
    for i in range(46, 55):
        close[i] = 1855.0 + (i - 45) * 2.0
        high[i] = close[i] + 2.0
        low[i] = close[i] - 1.0

    df = pd.DataFrame({
        "open": open_p,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume
    }, index=dates)
    df.index.name = "Datetime"
    return df


def test_labeler_identifies_sweep_and_run(sample_sweep_and_run_series):
    labeler = ObjectiveEventLabeler(
        swing_lookback=10,
        forward_horizon=8,
        atr_period=5,
        min_atr_expansion=1.0
    )
    
    events_df = labeler.detect_and_label_events(sample_sweep_and_run_series)
    
    assert not events_df.empty
    assert "event_type" in events_df.columns
    assert "outcome_label" in events_df.columns
    
    # Check that both SWEEP (1) and RUN (2) are detected
    outcomes = events_df["outcome_label"].values
    assert 1 in outcomes, "Expected at least one SWEEP label"
    assert 2 in outcomes, "Expected at least one RUN label"
    
    # Verify timestamps
    sweep_events = events_df[events_df["outcome_label"] == 1]
    run_events = events_df[events_df["outcome_label"] == 2]
    
    assert len(sweep_events) >= 1
    assert len(run_events) >= 1
