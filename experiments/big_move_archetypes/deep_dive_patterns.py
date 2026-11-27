import os
import pandas as pd
import numpy as np

def deep_dive_patterns():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_5m = os.path.join(base_dir, "data", "raw", "XAUUSD_5Y_5m.csv")
    csv_moves = os.path.join(os.path.dirname(__file__), "large_moves_5yr_archetypes.csv")

    df_5m = pd.read_csv(raw_5m)
    df_5m['Datetime'] = pd.to_datetime(df_5m['Datetime'])
    df_5m = df_5m.set_index('Datetime').sort_index()

    df_moves = pd.read_csv(csv_moves)
    df_moves['timestamp'] = pd.to_datetime(df_moves['timestamp'])

    highs = df_5m['high'].values
    lows = df_5m['low'].values
    closes = df_5m['close'].values
    opens = df_5m['open'].values
    times = df_5m.index

    # Map timestamps to bar indices
    time_to_idx = {t: idx for idx, t in enumerate(times)}

    judas_swings = 0
    box_breakouts = 0
    consecutive_expansion_bars = 0
    news_spike_instant = 0

    print("Analyzing micro-structure patterns of the 375 big moves...")

    patterns = []

    for _, row in df_moves.iterrows():
        t = row['timestamp']
        direction = row['direction']
        if t not in time_to_idx:
            continue
        idx = time_to_idx[t]

        # Pre-event 24 bars (2 hours)
        pre_h = highs[idx - 24 : idx]
        pre_l = lows[idx - 24 : idx]
        pre_c = closes[idx - 24 : idx]

        box_high = np.max(pre_h)
        box_low = np.min(pre_l)
        box_range = box_high - box_low

        # 1. Did a Judas Swing (Fakeout Trap) happen in the last 1-4 bars?
        # For Bull move: Did bar idx-2 or idx-1 make a new low below box_low, but close back inside?
        micro_low = np.min(lows[idx - 3 : idx])
        micro_high = np.max(highs[idx - 3 : idx])

        is_judas = False
        if direction == "BULL":
            if micro_low <= np.min(lows[idx - 24 : idx - 3]):
                is_judas = True
        else:
            if micro_high >= np.max(highs[idx - 24 : idx - 3]):
                is_judas = True

        # 2. Was it an explosive single candle (e.g. CPI/NFP news candle > 0.5% in 5 min)?
        candle_pct = abs(closes[idx + 1] - opens[idx + 1]) / opens[idx + 1]
        is_instant_news_spike = candle_pct >= 0.005  # > 0.5% in single 5M bar!

        # 3. Micro Structure: Higher Lows (for Bull) or Lower Highs (for Bear)
        # Check if the last 12 bars showed a micro-trend before the explosion
        half1_c = np.mean(closes[idx - 24 : idx - 12])
        half2_c = np.mean(closes[idx - 12 : idx])
        pre_momentum_aligned = (half2_c > half1_c) if direction == "BULL" else (half2_c < half1_c)

        patterns.append({
            "timestamp": t,
            "direction": direction,
            "is_judas": is_judas,
            "is_instant_news_spike": is_instant_news_spike,
            "pre_momentum_aligned": pre_momentum_aligned,
            "box_range_dollars": box_range,
            "first_bar_size_pct": candle_pct * 100
        })

    df_p = pd.DataFrame(patterns)

    print("\n" + "="*70)
    print("MICRO-CHART PATTERNS PRECEDING >= 1.2% MOVES")
    print("="*70)

    total = len(df_p)
    judas_pct = (df_p['is_judas'].sum() / total) * 100
    news_pct = (df_p['is_instant_news_spike'].sum() / total) * 100
    aligned_pct = (df_p['pre_momentum_aligned'].sum() / total) * 100

    print(f"Total Analyzed: {total}")
    print(f"1. Pre-Move Trap (Judas Swing / Stop Grab): {judas_pct:.1f}% ({df_p['is_judas'].sum()} events)")
    print(f"   -> Price swept the box opposite extreme in the final 15 minutes before exploding!")
    print(f"2. Instant News Spike (>0.5% in 5 mins)    : {news_pct:.1f}% ({df_p['is_instant_news_spike'].sum()} events)")
    print(f"   -> Pure macroeconomic releases (CPI, NFP, Fed Rate Decision).")
    print(f"3. Stealth Accumulation / Micro-Momentum   : {aligned_pct:.1f}% ({df_p['pre_momentum_aligned'].sum()} events)")
    print(f"   -> Higher Lows / Lower Highs building up inside the box before breakout.")
    print(f"4. Median Pre-Event 2-Hour Box Width       : ${df_p['box_range_dollars'].median():.2f}")

if __name__ == "__main__":
    deep_dive_patterns()
