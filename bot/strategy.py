import pandas as pd
import numpy as np
from bot.config import (
    EMA_FAST, EMA_SLOW, ATR_PERIOD,
    SL_BUFFER, SPREAD_COST, MIN_SL_POINTS, MAX_SL_POINTS
)

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df['close']
    h = df['high']
    l = df['low']
    prev_c = c.shift(1)

    df['ema9'] = c.ewm(span=EMA_FAST, adjust=False).mean()
    df['ema20'] = c.ewm(span=EMA_SLOW, adjust=False).mean()

    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df['atr'] = tr.rolling(ATR_PERIOD, min_periods=1).mean()
    return df

def check_setup(df: pd.DataFrame):
    """
    Checks the latest completed 3 candles for the GRG (Buy) or RGR (Sell) setup.
    Candles evaluated:
      - Bar t-2: Candle 1
      - Bar t-1: Candle 2 (Pullback / retest)
      - Bar t  : Candle 3 (Breakout candle)
    Returns a dict with signal details if triggered, else None.
    """
    if len(df) < 30:
        return None

    df = compute_indicators(df)
    
    # Use the last completed bar (index -1)
    i = len(df) - 1

    c = df['close'].values
    h = df['high'].values
    l = df['low'].values
    o = df['open'].values
    ema9 = df['ema9'].values
    ema20 = df['ema20'].values
    atr = df['atr'].values
    times = df.index

    c_atr = atr[i]
    if c_atr <= 0.05:
        return None

    # BUY Setup: GRG
    # 1. 9 EMA > 20 EMA
    # 2. Candle 1 (i-2) is GREEN
    # 3. Candle 2 (i-1) is RED & pulls back near 9 EMA
    # 4. Candle 3 (i) is GREEN & Closes ABOVE BOTH Candle 1 and Candle 2 Highs!
    is_buy = (
        (ema9[i] > ema20[i]) and
        (c[i-2] > o[i-2]) and
        (c[i-1] < o[i-1]) and
        (l[i-1] <= ema9[i-1] + 0.20 * c_atr) and
        (c[i] > o[i]) and
        (c[i] > max(h[i-1], h[i-2]))
    )

    # SELL Setup: RGR
    # 1. 9 EMA < 20 EMA
    # 2. Candle 1 (i-2) is RED
    # 3. Candle 2 (i-1) is GREEN & pulls back near 9 EMA
    # 4. Candle 3 (i) is RED & Closes BELOW BOTH Candle 1 and Candle 2 Lows!
    is_sell = (
        (ema9[i] < ema20[i]) and
        (c[i-2] < o[i-2]) and
        (c[i-1] > o[i-1]) and
        (h[i-1] >= ema9[i-1] - 0.20 * c_atr) and
        (c[i] < o[i]) and
        (c[i] < min(l[i-1], l[i-2]))
    )

    if not (is_buy or is_sell):
        return None

    trade_type = "BUY" if is_buy else "SELL"
    timestamp = str(times[i])

    if trade_type == "BUY":
        entry = round(c[i] + SPREAD_COST, 2)
        sl = round(min(l[i], l[i-1], l[i-2]) - SL_BUFFER, 2)
        sl_dist = round(entry - sl, 2)
        if sl_dist < MIN_SL_POINTS or sl_dist > MAX_SL_POINTS:
            return None
        tp = round(entry + (sl_dist * 2.0), 2)
    else:
        entry = round(c[i] - SPREAD_COST, 2)
        sl = round(max(h[i], h[i-1], h[i-2]) + SL_BUFFER, 2)
        sl_dist = round(sl - entry, 2)
        if sl_dist < MIN_SL_POINTS or sl_dist > MAX_SL_POINTS:
            return None
        tp = round(entry - (sl_dist * 2.0), 2)

    return {
        "type": trade_type,
        "entry_price": entry,
        "stop_loss": sl,
        "take_profit": tp,
        "sl_points": sl_dist,
        "tp_points": round(sl_dist * 2.0, 2),
        "signal_candle_time": timestamp,
        "candle_close": round(c[i], 2),
        "ema9": round(ema9[i], 2),
        "ema20": round(ema20[i], 2),
        "atr": round(c_atr, 2)
    }
