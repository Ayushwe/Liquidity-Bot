import os
import numpy as np
import pandas as pd

def test_refined_ema():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_2026_5m = os.path.join(base_dir, "data", "raw_2026", "XAUUSD_2026_5m.csv")
    raw_2026_1h = os.path.join(base_dir, "data", "raw_2026", "XAUUSD_2026_1h.csv")

    df_5m = pd.read_csv(raw_2026_5m)
    df_5m['Datetime'] = pd.to_datetime(df_5m['Datetime'])
    df_5m = df_5m.set_index('Datetime').sort_index()

    df_h1 = pd.read_csv(raw_2026_1h)
    df_h1['Datetime'] = pd.to_datetime(df_h1['Datetime'])
    df_h1 = df_h1.set_index('Datetime').sort_index()

    c = df_5m['close']
    h = df_5m['high']
    l = df_5m['low']
    o = df_5m['open']

    ema9 = c.ewm(span=9, adjust=False).mean().values
    ema20 = c.ewm(span=20, adjust=False).mean().values
    
    # 1H Trend (50 EMA on 1H reindexed to 5M)
    ema50_h1 = df_h1['close'].ewm(span=50, adjust=False).mean()
    h1_trend = ema50_h1.reindex(df_5m.index, method='ffill').values

    # ATR
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=1).mean().values

    closes = c.values
    highs = h.values
    lows = l.values
    opens = o.values
    times = df_5m.index

    print("=================================================================")
    print("TESTING REFINED 9/20 EMA PULLBACK (HTF 1H TREND + NY SESSION)")
    print("=================================================================")

    # Filters:
    # 1. 1H Trend Alignment (Price > 1H 50 EMA for Long, Price < 1H 50 EMA for Short)
    # 2. NY Session Only (12:00 - 18:00 UTC)
    # 3. Pullbacks ONLY (Not late crossovers)
    # 4. Trailing or 1:1.5 R:R with $0.30 spread

    for rr in [1.0, 1.2, 1.5, 2.0]:
        trades = []
        last_trade_bar = -999

        for i in range(100, len(df_5m) - 24):
            if i < last_trade_bar + 6:
                continue

            t = times[i]
            hr = t.hour
            # Only US / Active London Session (08:00 - 17:00 UTC)
            if not (8 <= hr <= 17):
                continue

            c_c = closes[i]
            c_h = highs[i]
            c_l = lows[i]
            c_o = opens[i]
            c_atr = atr[i]
            if c_atr <= 0.05:
                continue

            # Bullish Pullback:
            # 1H trend bullish (close > 1H EMA50)
            # 5M 9 EMA > 20 EMA
            # Price dips into 9-20 pocket (low <= ema9) and closes green above ema9
            is_bull = (c_c > h1_trend[i]) and (ema9[i] > ema20[i]) and (c_l <= ema9[i]) and (c_c > ema9[i]) and (c_c > c_o)

            # Bearish Pullback:
            # 1H trend bearish
            # 5M 9 EMA < 20 EMA
            # Price rallies into 9-20 pocket (high >= ema9) and closes red below ema9
            is_bear = (c_c < h1_trend[i]) and (ema9[i] < ema20[i]) and (c_h >= ema9[i]) and (c_c < ema9[i]) and (c_c < c_o)

            if is_bull:
                entry = c_c + 0.30
                sl = ema20[i] - (0.2 * c_atr)
                sl_dist = entry - sl
                if sl_dist <= 0.40 or sl_dist >= 15.0:
                    continue
                tp = entry + (sl_dist * rr)

                outcome = -1
                for step in range(1, 25):
                    fh = highs[i + step]
                    fl = lows[i + step]
                    if fl <= sl:
                        outcome = 0
                        break
                    elif fh >= tp:
                        outcome = 1
                        break
                if outcome == -1:
                    last_c = closes[i + 24]
                    outcome = 1 if (last_c - entry) > 0 else 0

                trades.append(outcome)
                last_trade_bar = i

            elif is_bear:
                entry = c_c - 0.30
                sl = ema20[i] + (0.2 * c_atr)
                sl_dist = sl - entry
                if sl_dist <= 0.40 or sl_dist >= 15.0:
                    continue
                tp = entry - (sl_dist * rr)

                outcome = -1
                for step in range(1, 25):
                    fh = highs[i + step]
                    fl = lows[i + step]
                    if fh >= sl:
                        outcome = 0
                        break
                    elif fl <= tp:
                        outcome = 1
                        break
                if outcome == -1:
                    last_c = closes[i + 24]
                    outcome = 1 if (entry - last_c) > 0 else 0

                trades.append(outcome)
                last_trade_bar = i

        tot = len(trades)
        wins = sum(trades)
        losses = tot - wins
        wr = (wins / tot) * 100 if tot > 0 else 0
        pf = (wins * rr) / (losses * 1.0) if losses > 0 else 0
        print(f"R:R = 1:{rr:<3.1f} | Trades: {tot:3d} ({tot/48:.1f}/day) | Wins: {wins:2d} | Losses: {losses:2d} | Win Rate: {wr:5.1f}% | Profit Factor: {pf:.2f}")

if __name__ == "__main__":
    test_refined_ema()
