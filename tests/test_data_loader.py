"""
Unit tests for Multi-Timeframe Data Loader & Synchronizer
Following TDD workflow: Tests written before implementation.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import sys

# Ensure src is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.loader import MultiTimeframeDataLoader

@pytest.fixture
def sample_data():
    """Create deterministic 1H and 5M synthetic data for testing point-in-time synchronization."""
    dates_5m = pd.date_range("2023-01-01 08:00", "2023-01-01 12:00", freq="5min")
    df_5m = pd.DataFrame({
        "open": np.linspace(1800, 1820, len(dates_5m)),
        "high": np.linspace(1802, 1822, len(dates_5m)),
        "low": np.linspace(1798, 1818, len(dates_5m)),
        "close": np.linspace(1801, 1821, len(dates_5m)),
        "volume": np.random.randint(100, 1000, len(dates_5m))
    }, index=dates_5m)
    df_5m.index.name = "Datetime"

    dates_1h = pd.date_range("2023-01-01 08:00", "2023-01-01 12:00", freq="1h")
    df_1h = pd.DataFrame({
        "open": [1800, 1805, 1810, 1815, 1820],
        "high": [1806, 1811, 1816, 1821, 1825],
        "low": [1798, 1803, 1808, 1813, 1818],
        "close": [1805, 1810, 1815, 1820, 1822],
        "volume": [5000, 5200, 5100, 4900, 3000]
    }, index=dates_1h)
    df_1h.index.name = "Datetime"

    return {"5m": df_5m, "1h": df_1h}


def test_point_in_time_no_lookahead(sample_data):
    """
    CRITICAL ANTI-LEAKAGE TEST:
    At timestamp 09:25 on 5M, the 1H candle for 09:00-10:00 is NOT completed yet.
    Therefore, the latest completed 1H candle MUST be the 08:00 candle (ending at 09:00).
    The system must NEVER leak the 09:00-10:00 close to an observation at 09:25!
    """
    loader = MultiTimeframeDataLoader(in_memory_dfs=sample_data)
    
    t_query = pd.Timestamp("2023-01-01 09:25:00")
    latest_1h = loader.get_latest_completed_htf(t_query, htf="1h")
    
    # The completed 1H bar before 09:25 is the 08:00-09:00 bar
    assert latest_1h is not None
    assert latest_1h.name == pd.Timestamp("2023-01-01 08:00:00")
    assert latest_1h["close"] == 1805


def test_point_in_time_exact_close(sample_data):
    """
    At timestamp 10:00 on 5M, the 09:00-10:00 1H bar has just completed.
    It is now valid to use the 09:00 1H bar.
    """
    loader = MultiTimeframeDataLoader(in_memory_dfs=sample_data)
    
    t_query = pd.Timestamp("2023-01-01 10:00:00")
    latest_1h = loader.get_latest_completed_htf(t_query, htf="1h")
    
    assert latest_1h is not None
    assert latest_1h.name == pd.Timestamp("2023-01-01 09:00:00")
    assert latest_1h["close"] == 1810


def test_sync_features(sample_data):
    """
    Test vector/batch merge of HTF features onto LTF dataframe without lookahead.
    """
    loader = MultiTimeframeDataLoader(in_memory_dfs=sample_data)
    synced = loader.align_htf_onto_ltf(ltf="5m", htf="1h", htf_cols=["close", "volume"])
    
    assert "htf_1h_close" in synced.columns
    # Check 09:25 has 08:00 1H close
    row_0925 = synced.loc["2023-01-01 09:25:00"]
    assert row_0925["htf_1h_close"] == 1805
    
    # Check 10:00 has 09:00 1H close
    row_1000 = synced.loc["2023-01-01 10:00:00"]
    assert row_1000["htf_1h_close"] == 1810
