"""
Objective Empirical Event Detector & Outcome Labeler
Classifies historical level breaches into Empirical Sweep, Empirical Run, or Neutral
based purely on post-breach forward path (zero trader rule imposition).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

class ObjectiveEventLabeler:
    """
    Labels price excursion events across key resistance/support levels.
    Outcome labels:
      1 = SWEEP (price breached level, failed to sustain, reversed strongly)
      2 = RUN   (price breached level, accelerated in breakout direction)
      0 = NEUTRAL / INDECISION (price chopped without definitive expansion)
    """

    def __init__(
        self,
        swing_lookback: int = 20,
        forward_horizon: int = 12,
        atr_period: int = 14,
        min_atr_expansion: float = 1.0
    ):
        self.swing_lookback = swing_lookback
        self.forward_horizon = forward_horizon
        self.atr_period = atr_period
        self.min_atr_expansion = min_atr_expansion

    def calculate_atr(self, df: pd.DataFrame) -> pd.Series:
        """Vectorized ATR calculation."""
        high = df["high"]
        low = df["low"]
        close = df["close"]
        prev_close = close.shift(1)
        
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        atr = tr.rolling(window=self.atr_period, min_periods=1).mean()
        return atr

    def detect_and_label_events(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Scans OHLCV for level breaches and assigns empirical outcome labels.
        Returns a DataFrame of detected events with their context and label.
        """
        df = df.copy()
        atr = self.calculate_atr(df)
        
        highs = df["high"].values
        lows = df["low"].values
        closes = df["close"].values
        opens = df["open"].values
        atr_vals = atr.values
        timestamps = df.index
        n = len(df)
        
        events = []
        
        # We need enough history for lookback and enough future for horizon
        start_idx = max(self.swing_lookback + 1, self.atr_period + 1)
        end_idx = n - self.forward_horizon
        
        for t in range(start_idx, end_idx):
            # Prior reference levels (strictly BEFORE bar t, so no lookahead)
            ref_high = np.max(highs[t - self.swing_lookback : t])
            ref_low = np.min(lows[t - self.swing_lookback : t])
            prev_high = highs[t - 1]
            prev_low = lows[t - 1]
            curr_high = highs[t]
            curr_low = lows[t]
            curr_atr = atr_vals[t]
            
            if curr_atr <= 1e-6:
                curr_atr = 1.0  # safety against divide-by-zero
                
            # 1. Upside breach event (Resistance Breach)
            if curr_high > ref_high and prev_high <= ref_high:
                # Forward window: t .. t + forward_horizon
                fwd_highs = highs[t : t + self.forward_horizon + 1]
                fwd_lows = lows[t : t + self.forward_horizon + 1]
                
                max_up = np.max(fwd_highs) - ref_high
                max_rev = ref_high - np.min(fwd_lows)
                
                r_up = max_up / curr_atr
                r_rev = max_rev / curr_atr
                
                label = 0
                if r_rev >= self.min_atr_expansion and r_rev > r_up:
                    label = 1  # SWEEP (Reversal)
                elif r_up >= self.min_atr_expansion and r_up > r_rev:
                    label = 2  # RUN (Continuation)
                    
                events.append({
                    "timestamp": timestamps[t],
                    "bar_index": t,
                    "event_direction": "UPSIDE",
                    "level_price": ref_high,
                    "breach_price": curr_high,
                    "atr": curr_atr,
                    "r_expansion": r_up,
                    "r_reversal": r_rev,
                    "outcome_label": label,
                    "event_type": "RESISTANCE_BREACH"
                })
                
            # 2. Downside breach event (Support Breach)
            elif curr_low < ref_low and prev_low >= ref_low:
                fwd_highs = highs[t : t + self.forward_horizon + 1]
                fwd_lows = lows[t : t + self.forward_horizon + 1]
                
                max_down = ref_low - np.min(fwd_lows)
                max_rev = np.max(fwd_highs) - ref_low
                
                r_down = max_down / curr_atr
                r_rev = max_rev / curr_atr
                
                label = 0
                if r_rev >= self.min_atr_expansion and r_rev > r_down:
                    label = 1  # SWEEP (Reversal)
                elif r_down >= self.min_atr_expansion and r_down > r_rev:
                    label = 2  # RUN (Continuation)
                    
                events.append({
                    "timestamp": timestamps[t],
                    "bar_index": t,
                    "event_direction": "DOWNSIDE",
                    "level_price": ref_low,
                    "breach_price": curr_low,
                    "atr": curr_atr,
                    "r_expansion": r_down,
                    "r_reversal": r_rev,
                    "outcome_label": label,
                    "event_type": "SUPPORT_BREACH"
                })
                
        if not events:
            return pd.DataFrame()
            
        events_df = pd.DataFrame(events)
        events_df = events_df.set_index("timestamp")
        return events_df
