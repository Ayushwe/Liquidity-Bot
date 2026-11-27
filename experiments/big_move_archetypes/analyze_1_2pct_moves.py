import os
import time
import numpy as np
import pandas as pd
from typing import Dict, List

def analyze_large_moves():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_5m = os.path.join(base_dir, "data", "raw", "XAUUSD_5Y_5m.csv")
    raw_1h = os.path.join(base_dir, "data", "raw", "XAUUSD_5Y_1h.csv")

    print(f"Loading 5-Year 5M & 1H datasets...")
    t0 = time.time()
    df_5m = pd.read_csv(raw_5m)
    df_5m['Datetime'] = pd.to_datetime(df_5m['Datetime'])
    df_5m = df_5m.set_index('Datetime').sort_index()

    df_h1 = pd.read_csv(raw_1h)
    df_h1['Datetime'] = pd.to_datetime(df_h1['Datetime'])
    df_h1 = df_h1.set_index('Datetime').sort_index()
    print(f"Loaded {len(df_5m):,} 5M bars in {time.time()-t0:.1f}s")

    # Technical Indicators on 5M
    print("Calculating technical indicators (EMAs, ATR, Volume, Swings)...")
    c = df_5m['close']
    h = df_5m['high']
    l = df_5m['low']
    o = df_5m['open']
    v = df_5m['volume']

    # EMAs
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    ema200 = c.ewm(span=200, adjust=False).mean()

    # ATR
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=1).mean()
    atr50 = tr.rolling(50, min_periods=1).mean()

    # Volume SMA
    vol_sma20 = v.rolling(20, min_periods=1).mean()

    # Convert to numpy for fast processing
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

    n = len(df_5m)
    move_threshold = 0.012  # 1.2%
    horizon_bars = 36       # within 36 bars (3 hours)
    lookback_bars = 36      # inspect 36 bars (3 hours) BEFORE the move

    print(f"\nScanning for >= 1.2% explosive directional moves (Horizon: <= 3 hours)...")
    bull_moves = []
    bear_moves = []

    last_event_bar = -999

    for i in range(lookback_bars, n - horizon_bars):
        # Embargo between events (at least 2 hours / 24 bars)
        if i < last_event_bar + 24:
            continue

        c_start = closes[i]
        
        # Look forward up to 36 bars
        fwd_closes = closes[i + 1 : i + horizon_bars + 1]
        fwd_max = np.max(fwd_closes)
        fwd_min = np.min(fwd_closes)

        up_pct = (fwd_max - c_start) / c_start
        down_pct = (c_start - fwd_min) / c_start

        # Check if upside explosion >= 1.2% and clean (up > down)
        if up_pct >= move_threshold and up_pct > (down_pct * 1.5):
            bull_moves.append(i)
            last_event_bar = i
        elif down_pct >= move_threshold and down_pct > (up_pct * 1.5):
            bear_moves.append(i)
            last_event_bar = i

    print(f"Total Bullish Explosions (>= +1.2%): {len(bull_moves)}")
    print(f"Total Bearish Explosions (>= -1.2%): {len(bear_moves)}")
    total_moves = len(bull_moves) + len(bear_moves)
    print(f"Total Explosive Events in 5 Years: {total_moves} (~{total_moves / 1250:.2f} per day)")

    # Analyze Pre-Event Fingerprints
    def analyze_fingerprints(indices, move_type="BULL"):
        details = []
        for idx in indices:
            t = timestamps[idx]
            c_now = closes[idx]
            atr_now = atr14_vals[idx]
            atr_base = atr50_vals[idx]

            # 1. Pre-event window (last 36 bars / 3 hours)
            pre_h = highs[idx - lookback_bars : idx]
            pre_l = lows[idx - lookback_bars : idx]
            pre_c = closes[idx - lookback_bars : idx]
            pre_v = volumes[idx - lookback_bars : idx]

            pre_max = np.max(pre_h)
            pre_min = np.min(pre_l)
            pre_range = pre_max - pre_min

            # A. Volatility Compression (Squeeze)
            # Is pre-event ATR lower than long-term ATR?
            atr_compression = atr_now / max(atr_base, 0.01)
            is_compressed = atr_compression < 0.85

            # B. Range Compression (Tight Box)
            # Range relative to price
            box_width_pct = (pre_range / c_now) * 100

            # C. EMA Interactions
            dist_ema20 = abs(c_now - ema20_vals[idx]) / max(atr_now, 0.01)
            dist_ema50 = abs(c_now - ema50_vals[idx]) / max(atr_now, 0.01)
            dist_ema200 = abs(c_now - ema200_vals[idx]) / max(atr_now, 0.01)

            # Did price bounce off EMA (within 0.3 ATR of EMA)?
            bounce_ema20 = dist_ema20 <= 0.35
            bounce_ema50 = dist_ema50 <= 0.35
            bounce_ema200 = dist_ema200 <= 0.35

            # EMA Stack Order
            bull_ema_stack = (ema20_vals[idx] > ema50_vals[idx] > ema200_vals[idx])
            bear_ema_stack = (ema20_vals[idx] < ema50_vals[idx] < ema200_vals[idx])

            # D. Fibonacci Retracement of the Pre-Event Swing
            # Swing from pre_min to pre_max
            if pre_range > 0:
                if move_type == "BULL":
                    # How deep did it retrace before launching?
                    # Fib 0 = pre_min, Fib 1 = pre_max
                    fib_level = (c_now - pre_min) / pre_range
                else:
                    fib_level = (pre_max - c_now) / pre_range
            else:
                fib_level = 0.5

            is_fib_golden_pocket = (0.50 <= fib_level <= 0.65)

            # E. Liquidity Sweep / Fakeout immediately before move (last 1-6 bars)
            # Did price take out the low (for bull) or high (for bear) of the last 12 bars right before exploding?
            micro_l = lows[idx - 6 : idx]
            micro_h = highs[idx - 6 : idx]
            prior_12_min = np.min(lows[idx - 18 : idx - 6]) if idx >= 18 else pre_min
            prior_12_max = np.max(highs[idx - 18 : idx - 6]) if idx >= 18 else pre_max

            if move_type == "BULL":
                # Liquidity grab: Did micro low pierce prior 12 min, and current close is above it?
                pre_sweep = (np.min(micro_l) <= prior_12_min) and (c_now > prior_12_min)
            else:
                pre_sweep = (np.max(micro_h) >= prior_12_max) and (c_now < prior_12_max)

            # F. Session / Time of Day
            hour = t.hour
            if 0 <= hour < 7:
                session = "Asia"
            elif 7 <= hour < 12:
                session = "London_Open"
            elif 12 <= hour < 17:
                session = "NY_Open_US_News"
            elif 17 <= hour < 21:
                session = "NY_Afternoon"
            else:
                session = "Market_Close"

            # G. Volume Profile / Dry-up
            # Average volume in pre-event window vs 20-period average
            vol_ratio = np.mean(pre_v) / max(vol_sma_vals[idx], 1.0)
            vol_dryup = vol_ratio < 0.85

            details.append({
                "timestamp": t,
                "session": session,
                "is_compressed": is_compressed,
                "atr_compression": atr_compression,
                "box_width_pct": box_width_pct,
                "bounce_ema20": bounce_ema20,
                "bounce_ema50": bounce_ema50,
                "bounce_ema200": bounce_ema200,
                "bull_ema_stack": bull_ema_stack,
                "bear_ema_stack": bear_ema_stack,
                "fib_level": fib_level,
                "is_fib_golden_pocket": is_fib_golden_pocket,
                "pre_sweep": pre_sweep,
                "vol_dryup": vol_dryup
            })
        return pd.DataFrame(details)

    df_bull = analyze_fingerprints(bull_moves, "BULL")
    df_bear = analyze_fingerprints(bear_moves, "BEAR")

    # Generate Aggregate Statistical Breakdown
    print("\n" + "="*70)
    print("STATISTICAL FINGERPRINTS OF EXPLOSIVE MOVES (>= 1.2% in <= 3h)")
    print("="*70)

    def print_stats(df, name):
        total = len(df)
        print(f"\n--- {name} EXPLOSIONS (Total Events: {total}) ---")
        
        # 1. Sessions
        print("\n1. Session Distribution:")
        sess_counts = df['session'].value_counts()
        for s, cnt in sess_counts.items():
            print(f"   * {s:18s}: {cnt:4d} ({cnt/total*100:5.1f}%)")

        # 2. Volatility Compression
        comp_pct = (df['is_compressed'].sum() / total) * 100
        avg_box = df['box_width_pct'].median()
        print(f"\n2. Volatility Compression / Squeeze:")
        print(f"   * Pre-event ATR Squeeze (< 0.85x base) : {comp_pct:.1f}% of events")
        print(f"   * Median 3-Hour Consolidation Box Width: {avg_box:.2f}% of price")

        # 3. EMA Interactions
        b20 = (df['bounce_ema20'].sum() / total) * 100
        b50 = (df['bounce_ema50'].sum() / total) * 100
        b200 = (df['bounce_ema200'].sum() / total) * 100
        print(f"\n3. EMA Bounce / Proximity before launch:")
        print(f"   * Direct 20 EMA Bounce : {b20:.1f}%")
        print(f"   * Direct 50 EMA Bounce : {b50:.1f}%")
        print(f"   * Direct 200 EMA Bounce: {b200:.1f}%")

        # 4. Fibonacci Retracement
        fib_gp = (df['is_fib_golden_pocket'].sum() / total) * 100
        med_fib = df['fib_level'].median()
        print(f"\n4. Fibonacci Retracement:")
        print(f"   * Launched from Golden Pocket (50%-65% Fib): {fib_gp:.1f}%")
        print(f"   * Median Launch Level                     : {med_fib*100:.1f}% of swing")

        # 5. Liquidity Sweep / Fakeout just before the run
        sw_pct = (df['pre_sweep'].sum() / total) * 100
        print(f"\n5. Liquidity Sweep / Trap Right Before Explosion:")
        print(f"   * Swept prior low/high within 6 bars prior: {sw_pct:.1f}%")

        # 6. Volume Dry-up
        v_dry = (df['vol_dryup'].sum() / total) * 100
        print(f"\n6. Volume Dry-Up during consolidation:")
        print(f"   * Volume was dried up (<0.85x SMA)       : {v_dry:.1f}%")

    print_stats(df_bull, "BULLISH (UP >= +1.2%)")
    print_stats(df_bear, "BEARISH (DOWN >= -1.2%)")

    # Combine both and save report
    df_combined = pd.concat([df_bull.assign(direction='BULL'), df_bear.assign(direction='BEAR')])
    out_csv = os.path.join(os.path.dirname(__file__), "large_moves_5yr_archetypes.csv")
    df_combined.to_csv(out_csv, index=False)
    print(f"\nSaved detailed move events to: {out_csv}")

if __name__ == "__main__":
    analyze_large_moves()
