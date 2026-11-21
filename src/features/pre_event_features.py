"""
Pre-Event Multi-Timeframe Feature Extractor
Extracts quantitative microstructure, compression, approach dynamics, and session features
without imposing subjective trading definitions.
"""

import numpy as np
import pandas as pd
from typing import Optional

class PreEventFeatureExtractor:
    """
    Computes objective pre-event features on an OHLCV DataFrame.
    Features include:
    1. Volatility compression (ATR ratio, Bollinger Bandwidth)
    2. Approach momentum & velocity (multi-bar price velocity, RSI, candle geometry)
    3. Volume expansion / activity ratio
    4. Session & temporal cycle features
    """

    def __init__(
        self,
        short_atr_period: int = 5,
        long_atr_period: int = 30,
        bb_period: int = 20,
        rsi_period: int = 14,
        vol_avg_period: int = 20
    ):
        self.short_atr_period = short_atr_period
        self.long_atr_period = long_atr_period
        self.bb_period = bb_period
        self.rsi_period = rsi_period
        self.vol_avg_period = vol_avg_period

    def calculate_atr(self, df: pd.DataFrame, period: int) -> pd.Series:
        """True Range and rolling ATR."""
        prev_close = df["close"].shift(1)
        tr1 = df["high"] - df["low"]
        tr2 = (df["high"] - prev_close).abs()
        tr3 = (df["low"] - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=period, min_periods=1).mean()

    def calculate_rsi(self, series: pd.Series, period: int) -> pd.Series:
        """Standard Wilder's RSI."""
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        
        avg_gain = gain.rolling(window=period, min_periods=period).mean()
        avg_loss = loss.rolling(window=period, min_periods=period).mean()
        
        rs = avg_gain / (avg_loss + 1e-9)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return rsi.fillna(50.0)

    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates all pre-event features for every candle in the DataFrame.
        """
        feats = df.copy()
        
        # 1. Volatility Compression Features
        short_atr = self.calculate_atr(df, self.short_atr_period)
        long_atr = self.calculate_atr(df, self.long_atr_period)
        feats["atr_compression_ratio"] = short_atr / (long_atr + 1e-9)
        
        # Bollinger Bands & Bandwidth
        rolling_mean = df["close"].rolling(window=self.bb_period, min_periods=1).mean()
        rolling_std = df["close"].rolling(window=self.bb_period, min_periods=1).std().fillna(0)
        bb_upper = rolling_mean + 2.0 * rolling_std
        bb_lower = rolling_mean - 2.0 * rolling_std
        feats["bollinger_bandwidth"] = (bb_upper - bb_lower) / (rolling_mean + 1e-9)
        
        # 2. Approach Dynamics & Momentum
        # Price velocity over last 3 and 5 bars normalized by ATR
        price_diff_3b = df["close"] - df["close"].shift(3)
        price_diff_5b = df["close"] - df["close"].shift(5)
        feats["approach_velocity_3b"] = price_diff_3b / (short_atr + 1e-9)
        feats["approach_velocity_5b"] = price_diff_5b / (short_atr + 1e-9)
        
        feats["pre_event_rsi"] = self.calculate_rsi(df["close"], self.rsi_period)
        
        # 3. Volume Activity
        avg_vol = df["volume"].rolling(window=self.vol_avg_period, min_periods=1).mean()
        feats["pre_event_volume_ratio"] = df["volume"] / (avg_vol + 1e-9)
        
        # 4. Candlestick Geometry
        candle_range = (df["high"] - df["low"]).clip(lower=1e-6)
        body_size = (df["close"] - df["open"]).abs()
        feats["candle_body_ratio"] = body_size / candle_range
        
        upper_wick = df["high"] - df[["open", "close"]].max(axis=1)
        lower_wick = df[["open", "close"]].min(axis=1) - df["low"]
        feats["upper_wick_ratio"] = upper_wick / candle_range
        feats["lower_wick_ratio"] = lower_wick / candle_range
        
        # 5. Temporal / Session features
        if isinstance(df.index, pd.DatetimeIndex):
            hour = df.index.hour
            feats["hour_of_day"] = hour
            feats["day_of_week"] = df.index.dayofweek
            
            # Sessions (GMT based):
            # Asian: 00:00 - 08:00 (0)
            # London: 08:00 - 13:00 (1)
            # NY: 13:00 - 21:00 (2)
            # Overlap (London/NY): 13:00 - 16:00 (3)
            session = np.zeros(len(df), dtype=int)
            session[(hour >= 0) & (hour < 8)] = 0
            session[(hour >= 8) & (hour < 13)] = 1
            session[(hour >= 13) & (hour < 21)] = 2
            session[(hour >= 13) & (hour < 16)] = 3
            feats["session_id"] = session
            
        return feats
