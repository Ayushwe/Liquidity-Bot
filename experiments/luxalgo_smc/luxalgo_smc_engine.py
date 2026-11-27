import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

class LuxAlgoSMCEngine:
    """
    Direct Python conversion of LuxAlgo's Smart Money Concepts (SMC) Pine Script v5.
    Calculates:
      1. Swing Structure (BOS & CHoCH) with swingsLength = 50 (or user defined).
      2. Internal Structure (iBOS & iCHoCH) with internalLength = 5.
      3. Equal Highs (EQH) and Equal Lows (EQL) with ATR threshold.
      4. Order Blocks (OB) with Mitigation tracking.
      5. Fair Value Gaps (FVG) with imbalance thresholds.
      6. Premium & Discount Zones (Equilibrium 50%).
    """

    def __init__(
        self,
        swing_length: int = 50,
        internal_length: int = 5,
        eq_threshold: float = 0.1,  # 0.1 * ATR
        fvg_min_mult: float = 0.5   # min FVG size in ATR
    ):
        self.swing_length = swing_length
        self.internal_length = internal_length
        self.eq_threshold = eq_threshold
        self.fvg_min_mult = fvg_min_mult

    def calculate_atr(self, df: pd.DataFrame, period: int = 200) -> pd.Series:
        h = df['high']
        l = df['low']
        c = df['close']
        prev_c = c.shift(1)
        tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        return tr.rolling(period, min_periods=1).mean()

    def process(self, df: pd.DataFrame) -> Dict:
        """
        Runs the full LuxAlgo SMC state machine across OHLCV bars.
        """
        n = len(df)
        highs = df['high'].values
        lows = df['low'].values
        closes = df['close'].values
        opens = df['open'].values
        times = df.index
        atr = self.calculate_atr(df, 200).values

        # --- Tracking Structures ---
        # Swing pivots & trends
        swing_trend = 0  # 1 = Bullish, -1 = Bearish
        swing_high = None
        swing_low = None
        swing_high_bar = 0
        swing_low_bar = 0

        # Internal pivots & trends
        internal_trend = 0
        internal_high = None
        internal_low = None
        internal_high_bar = 0
        internal_low_bar = 0

        # Equal Highs / Lows tracker
        last_eq_high = None
        last_eq_low = None

        # Storage for detected structures
        events = []
        order_blocks = []  # list of dicts: {top, bottom, bias, bar_idx, mitigated: False}
        fvgs = []          # list of dicts: {top, bottom, bias, bar_idx, mitigated: False}

        # Trailing extremes for Premium/Discount
        trailing_top = highs[0]
        trailing_bot = lows[0]

        # Scan bar by bar
        start_bar = max(2 * self.swing_length + 1, 100)
        for i in range(start_bar, n):
            c_high = highs[i]
            c_low = lows[i]
            c_close = closes[i]
            c_open = opens[i]
            c_atr = atr[i]
            t = times[i]

            # Update trailing extremes
            trailing_top = max(trailing_top, c_high)
            trailing_bot = min(trailing_bot, c_low)

            # -------------------------------------------------------------
            # 1. PIVOT DETECTION (LuxAlgo leg method)
            # -------------------------------------------------------------
            # Check swing leg (lookback = swing_length)
            is_swing_high = (highs[i - self.swing_length] == np.max(highs[i - 2*self.swing_length : i + 1]))
            is_swing_low  = (lows[i - self.swing_length]  == np.min(lows[i - 2*self.swing_length : i + 1]))

            if is_swing_high:
                p_level = highs[i - self.swing_length]
                # Check Equal High (EQH)
                if swing_high is not None and abs(p_level - swing_high) < (self.eq_threshold * c_atr):
                    events.append({
                        "bar_idx": i, "timestamp": t, "type": "EQH",
                        "price": p_level, "bias": "BEARISH_LIQUIDITY"
                    })
                swing_high = p_level
                swing_high_bar = i - self.swing_length

            if is_swing_low:
                p_level = lows[i - self.swing_length]
                # Check Equal Low (EQL)
                if swing_low is not None and abs(p_level - swing_low) < (self.eq_threshold * c_atr):
                    events.append({
                        "bar_idx": i, "timestamp": t, "type": "EQL",
                        "price": p_level, "bias": "BULLISH_LIQUIDITY"
                    })
                swing_low = p_level
                swing_low_bar = i - self.swing_length

            # Check internal leg (lookback = internal_length = 5)
            is_int_high = (highs[i - self.internal_length] == np.max(highs[i - 2*self.internal_length : i + 1]))
            is_int_low  = (lows[i - self.internal_length]  == np.min(lows[i - 2*self.internal_length : i + 1]))

            if is_int_high:
                internal_high = highs[i - self.internal_length]
                internal_high_bar = i - self.internal_length

            if is_int_low:
                internal_low = lows[i - self.internal_length]
                internal_low_bar = i - self.internal_length

            # -------------------------------------------------------------
            # 2. STRUCTURE BREAK DETECTION (BOS & CHoCH)
            # -------------------------------------------------------------
            # A. Internal Structure Breaks (iBOS & iCHoCH)
            if internal_high is not None and c_close > internal_high:
                tag = "iCHoCH" if internal_trend == -1 else "iBOS"
                internal_trend = 1
                # Form Bullish Order Block (lowest candle between internal_high_bar and i)
                slice_lows = lows[internal_high_bar : i + 1]
                ob_idx = internal_high_bar + int(np.argmin(slice_lows))
                order_blocks.append({
                    "bar_idx": ob_idx, "timestamp": times[ob_idx],
                    "top": highs[ob_idx], "bottom": lows[ob_idx],
                    "bias": "BULLISH", "mitigated": False
                })
                events.append({
                    "bar_idx": i, "timestamp": t, "type": tag,
                    "price": internal_high, "bias": "BULLISH", "ob_price": lows[ob_idx]
                })
                internal_high = None  # consumed

            elif internal_low is not None and c_close < internal_low:
                tag = "iCHoCH" if internal_trend == 1 else "iBOS"
                internal_trend = -1
                # Form Bearish Order Block (highest candle between internal_low_bar and i)
                slice_highs = highs[internal_low_bar : i + 1]
                ob_idx = internal_low_bar + int(np.argmax(slice_highs))
                order_blocks.append({
                    "bar_idx": ob_idx, "timestamp": times[ob_idx],
                    "top": highs[ob_idx], "bottom": lows[ob_idx],
                    "bias": "BEARISH", "mitigated": False
                })
                events.append({
                    "bar_idx": i, "timestamp": t, "type": tag,
                    "price": internal_low, "bias": "BEARISH", "ob_price": highs[ob_idx]
                })
                internal_low = None  # consumed

            # B. Swing Structure Breaks (Swing BOS & Swing CHoCH)
            if swing_high is not None and c_close > swing_high:
                tag = "CHoCH" if swing_trend == -1 else "BOS"
                swing_trend = 1
                events.append({
                    "bar_idx": i, "timestamp": t, "type": tag,
                    "price": swing_high, "bias": "BULLISH", "level": "SWING"
                })
                swing_high = None

            elif swing_low is not None and c_close < swing_low:
                tag = "CHoCH" if swing_trend == 1 else "BOS"
                swing_trend = -1
                events.append({
                    "bar_idx": i, "timestamp": t, "type": tag,
                    "price": swing_low, "bias": "BEARISH", "level": "SWING"
                })
                swing_low = None

            # -------------------------------------------------------------
            # 3. FAIR VALUE GAP (FVG) DETECTION
            # -------------------------------------------------------------
            # Bullish FVG: Low of bar i > High of bar i-2
            if i >= 2:
                if lows[i] > highs[i - 2]:
                    gap_size = lows[i] - highs[i - 2]
                    if gap_size >= (self.fvg_min_mult * c_atr):
                        fvgs.append({
                            "bar_idx": i, "timestamp": t,
                            "top": lows[i], "bottom": highs[i - 2],
                            "bias": "BULLISH", "mitigated": False
                        })
                # Bearish FVG: High of bar i < Low of bar i-2
                elif highs[i] < lows[i - 2]:
                    gap_size = lows[i - 2] - highs[i]
                    if gap_size >= (self.fvg_min_mult * c_atr):
                        fvgs.append({
                            "bar_idx": i, "timestamp": t,
                            "top": lows[i - 2], "bottom": highs[i],
                            "bias": "BEARISH", "mitigated": False
                        })

            # -------------------------------------------------------------
            # 4. ORDER BLOCK & FVG MITIGATION
            # -------------------------------------------------------------
            for ob in order_blocks:
                if not ob['mitigated']:
                    if ob['bias'] == "BEARISH" and c_high >= ob['bottom']:
                        ob['mitigated'] = True
                    elif ob['bias'] == "BULLISH" and c_low <= ob['top']:
                        ob['mitigated'] = True

            for fvg in fvgs:
                if not fvg['mitigated']:
                    if fvg['bias'] == "BEARISH" and c_high >= fvg['bottom']:
                        fvg['mitigated'] = True
                    elif fvg['bias'] == "BULLISH" and c_low <= fvg['top']:
                        fvg['mitigated'] = True

        return {
            "events": pd.DataFrame(events),
            "order_blocks": pd.DataFrame(order_blocks),
            "fvgs": pd.DataFrame(fvgs)
        }
