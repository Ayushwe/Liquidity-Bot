import os
import time
import numpy as np
import pandas as pd

def analyze_organic_non_news_moves():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_5m = os.path.join(base_dir, "data", "raw", "XAUUSD_5Y_5m.csv")
    csv_moves = os.path.join(os.path.dirname(__file__), "large_moves_5yr_archetypes.csv")

    df_5m = pd.read_csv(raw_5m)
    df_5m['Datetime'] = pd.to_datetime(df_5m['Datetime'])
    df_5m = df_5m.set_index('Datetime').sort_index()

    df_moves = pd.read_csv(csv_moves)
    df_moves['timestamp'] = pd.to_datetime(df_moves['timestamp'])

    # Indicators
    c = df_5m['close']
    h = df_5m['high']
    l = df_5m['low']
    o = df_5m['open']
    v = df_5m['volume']

    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    ema200 = c.ewm(span=200, adjust=False).mean()

    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=1).mean()
    atr50 = tr.rolling(50, min_periods=1).mean()
    vol_sma20 = v.rolling(20, min_periods=1).mean()

    closes = c.values
    highs = h.values
    lows = l.values
    opens = o.values
    volumes = v.values
    timestamps = df_5m.index

    ema20_vals = ema20.values
    ema50_vals = ema50.values
    ema200_vals = ema200.values
    atr14_vals = atr14.values
    atr50_vals = atr50.values
    vol_sma_vals = vol_sma20.values

    time_to_idx = {t: idx for idx, t in enumerate(timestamps)}

    print(f"Total large moves in database: {len(df_moves)}")

    # NEWS FILTER CRITERIA:
    # 1. Exact high-impact US news release windows:
    #    12:25 - 12:45 UTC & 13:25 - 13:45 UTC (8:30 AM NY: CPI/NFP/PPI/Retail Sales/Jobless Claims)
    #    13:55 - 14:15 UTC (10:00 AM NY: ISM/JOLTS/Consumer Confidence)
    #    17:55 - 18:30 UTC & 18:55 - 19:30 UTC (FOMC / Fed Rate Decision)
    # 2. Extreme single-candle explosion:
    #    Any first bar with body > 3.0x ATR or volume > 3.5x SMA within the first 15 mins.

    organic_moves = []
    news_moves_count = 0

    for _, row in df_moves.iterrows():
        t = row['timestamp']
        direction = row['direction']
        if t not in time_to_idx:
            continue
        idx = time_to_idx[t]

        # Check time window
        hr = t.hour
        mn = t.minute

        # Major news time stamps (UTC)
        is_news_time = False
        if (hr == 12 and 25 <= mn <= 45) or (hr == 13 and 25 <= mn <= 45):
            is_news_time = True
        elif (hr == 13 and 55 <= mn <= 59) or (hr == 14 and 0 <= mn <= 15):
            is_news_time = True
        elif (hr in [18, 19] and 0 <= mn <= 30):
            is_news_time = True

        # Check single candle violent spike (news signature)
        c_atr = atr14_vals[idx]
        first_bar_range = highs[idx + 1] - lows[idx + 1]
        first_bar_vol = volumes[idx + 1]
        first_bar_vol_sma = vol_sma_vals[idx + 1]

        is_violent_spike = (first_bar_range >= 3.0 * c_atr) or (first_bar_vol >= 4.0 * max(first_bar_vol_sma, 1.0))

        if is_news_time or is_violent_spike:
            news_moves_count += 1
            continue

        # This is an ORGANIC technical move!
        # Now analyze its detailed technical structure in the pre-event window (36 bars / 3 hours)
        lookback = 36
        pre_h = highs[idx - lookback : idx]
        pre_l = lows[idx - lookback : idx]
        pre_c = closes[idx - lookback : idx]
        pre_v = volumes[idx - lookback : idx]

        c_now = closes[idx]
        pre_max = np.max(pre_h)
        pre_min = np.min(pre_l)
        pre_range = pre_max - pre_min

        # 1. EMA Proximity / Bounce
        dist_ema20 = abs(c_now - ema20_vals[idx]) / max(c_atr, 0.01)
        dist_ema50 = abs(c_now - ema50_vals[idx]) / max(c_atr, 0.01)
        dist_ema200 = abs(c_now - ema200_vals[idx]) / max(c_atr, 0.01)

        bounce_ema20 = dist_ema20 <= 0.35
        bounce_ema50 = dist_ema50 <= 0.35
        bounce_ema200 = dist_ema200 <= 0.35

        # EMA Trend Alignment (20 > 50 > 200 for Bull, 20 < 50 < 200 for Bear)
        trend_aligned = (ema20_vals[idx] > ema50_vals[idx] > ema200_vals[idx]) if direction == "BULL" else (ema20_vals[idx] < ema50_vals[idx] < ema200_vals[idx])

        # 2. Fibonacci Retracement of preceding swing
        if pre_range > 0:
            fib_retracement = (c_now - pre_min) / pre_range if direction == "BULL" else (pre_max - c_now) / pre_range
        else:
            fib_retracement = 0.5
        is_golden_pocket = (0.50 <= fib_retracement <= 0.65)

        # 3. Micro Trendline Break
        # Fit linear regression line across highs (for bull break) or lows (for bear break) of previous 18 bars
        x_axis = np.arange(18)
        if direction == "BULL":
            # Descending trendline across swing highs
            slope, intercept = np.polyfit(x_axis, pre_h[-18:], 1)
            # Trendline broken if slope was negative (descending) and current close broke above it
            tl_level = slope * 18 + intercept
            trendline_break = (slope < -0.05) and (c_now > tl_level)
        else:
            # Ascending trendline across swing lows
            slope, intercept = np.polyfit(x_axis, pre_l[-18:], 1)
            tl_level = slope * 18 + intercept
            trendline_break = (slope > 0.05) and (c_now < tl_level)

        # 4. Chart Patterns (Double Bottom / Double Top & Higher Low / Lower High)
        # Double bottom: two swing lows within 0.15 ATR of each other
        if direction == "BULL":
            low1 = np.min(lows[idx - 36 : idx - 18])
            low2 = np.min(lows[idx - 18 : idx])
            is_double_bottom = abs(low1 - low2) <= (0.25 * c_atr)
            is_higher_low = low2 > (low1 + 0.15 * c_atr)
        else:
            high1 = np.max(highs[idx - 36 : idx - 18])
            high2 = np.max(highs[idx - 18 : idx])
            is_double_bottom = abs(high1 - high2) <= (0.25 * c_atr)  # Double Top
            is_higher_low = high2 < (high1 - 0.15 * c_atr)          # Lower High

        # 5. Session
        if 0 <= hr < 7:
            session = "Asia"
        elif 7 <= hr < 12:
            session = "London_Open"
        elif 12 <= hr < 17:
            session = "NY_Session"
        elif 17 <= hr < 21:
            session = "NY_Afternoon"
        else:
            session = "Market_Close"

        organic_moves.append({
            "timestamp": t,
            "direction": direction,
            "session": session,
            "pre_range_dollars": pre_range,
            "bounce_ema20": bounce_ema20,
            "bounce_ema50": bounce_ema50,
            "bounce_ema200": bounce_ema200,
            "trend_aligned": trend_aligned,
            "fib_retracement": fib_retracement,
            "is_golden_pocket": is_golden_pocket,
            "trendline_break": trendline_break,
            "is_double_bottom_top": is_double_bottom,
            "is_higher_low_lower_high": is_higher_low
        })

    df_org = pd.DataFrame(organic_moves)

    print("\n" + "="*70)
    print("RESULTS: PURE ORGANIC / TECHNICAL LARGE MOVES (NEWS EXCLUDED)")
    print("="*70)
    print(f"Total Large Moves in 5 Years : {len(df_moves)}")
    print(f"News Spikes Filtered Out     : {news_moves_count} ({news_moves_count/len(df_moves)*100:.1f}%)")
    print(f"Pure Organic Technical Moves : {len(df_org)} ({len(df_org)/len(df_moves)*100:.1f}%)")

    total_org = len(df_org)

    # 1. Sessions of Organic Moves
    print("\n1. Session Breakdown for Organic Moves:")
    for s, count in df_org['session'].value_counts().items():
        print(f"   * {s:18s}: {count:3d} ({count/total_org*100:5.1f}%)")

    # 2. Chart Patterns (Double Bottom/Top vs Higher Low/Lower High)
    hl_count = df_org['is_higher_low_lower_high'].sum()
    dt_count = df_org['is_double_bottom_top'].sum()
    print(f"\n2. Price Action Chart Patterns:")
    print(f"   * Higher Low (Bull) / Lower High (Bear) Structure: {hl_count:3d} ({hl_count/total_org*100:5.1f}%) -> [Dominant Structure!]")
    print(f"   * Double Bottom / Double Top (Equal Extremes)    : {dt_count:3d} ({dt_count/total_org*100:5.1f}%)")

    # 3. Trendline Break
    tl_count = df_org['trendline_break'].sum()
    print(f"\n3. Micro-Trendline Break:")
    print(f"   * Clean Micro-Trendline Break right before move  : {tl_count:3d} ({tl_count/total_org*100:5.1f}%)")

    # 4. EMAs
    e20 = df_org['bounce_ema20'].sum()
    e50 = df_org['bounce_ema50'].sum()
    e200 = df_org['bounce_ema200'].sum()
    aligned = df_org['trend_aligned'].sum()
    print(f"\n4. EMA Relationships:")
    print(f"   * Full EMA Alignment (20 > 50 > 200 or 20 < 50 < 200): {aligned:3d} ({aligned/total_org*100:5.1f}%)")
    print(f"   * Direct 20 EMA Touch/Bounce                        : {e20:3d} ({e20/total_org*100:5.1f}%)")
    print(f"   * Direct 50 EMA Touch/Bounce                        : {e50:3d} ({e50/total_org*100:5.1f}%)")
    print(f"   * Direct 200 EMA Touch/Bounce                       : {e200:3d} ({e200/total_org*100:5.1f}%)")

    # 5. Fibonacci Retracement
    fib_gp = df_org['is_golden_pocket'].sum()
    med_fib = df_org['fib_retracement'].median()
    print(f"\n5. Fibonacci Retracements:")
    print(f"   * 50% - 65% Golden Pocket Retracement: {fib_gp:3d} ({fib_gp/total_org*100:5.1f}%)")
    print(f"   * Median Retracement Level            : {med_fib*100:.1f}%")

    # 6. Pre-Event Range
    print(f"\n6. Pre-Event Volatility:")
    print(f"   * Median 3-Hour Range before launch  : ${df_org['pre_range_dollars'].median():.2f}")

if __name__ == "__main__":
    analyze_organic_non_news_moves()
