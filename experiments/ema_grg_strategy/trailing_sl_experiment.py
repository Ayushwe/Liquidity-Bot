import os
import pandas as pd
import numpy as np

base_dir = r"d:\liquidity-bot"
raw_2026_5m = os.path.join(base_dir, "data", "raw_2026", "XAUUSD_2026_5m.csv")
raw_5y_5m = os.path.join(base_dir, "data", "raw", "XAUUSD_5Y_5m.csv")

def evaluate_trailing(csv_path, dataset_name, max_hold_bars=72):
    df = pd.read_csv(csv_path)
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    df = df.set_index('Datetime').sort_index()

    c = df['close'].values
    h = df['high'].values
    l = df['low'].values
    o = df['open'].values
    ema9 = df['close'].ewm(span=9, adjust=False).mean().values
    ema20 = df['close'].ewm(span=20, adjust=False).mean().values
    prev_c = df['close'].shift(1)
    tr = pd.concat([df['high'] - df['low'], (df['high'] - prev_c).abs(), (df['low'] - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=1).mean().values
    times = df.index
    spread_cost = 0.30
    sl_buffer = 2.0

    modes = ['baseline_fixed_2r', 'scenario_1_half_trail', 'scenario_2_full_trail']
    results = {m: [] for m in modes}

    n = len(df)
    last_trade_bar = -999

    for i in range(100, n - max_hold_bars):
        if i < last_trade_bar + 3:
            continue
        c_atr = atr[i]
        if c_atr <= 0.05:
            continue

        is_buy = (
            (ema9[i] > ema20[i]) and
            (c[i-2] > o[i-2]) and
            (c[i-1] < o[i-1]) and
            (l[i-1] <= ema9[i-1] + 0.20 * c_atr) and
            (c[i] > o[i]) and
            (c[i] > max(h[i-1], h[i-2]))
        )
        is_sell = (
            (ema9[i] < ema20[i]) and
            (c[i-2] < o[i-2]) and
            (c[i-1] > o[i-1]) and
            (h[i-1] >= ema9[i-1] - 0.20 * c_atr) and
            (c[i] < o[i]) and
            (c[i] < min(l[i-1], l[i-2]))
        )

        if not (is_buy or is_sell):
            continue

        is_b = is_buy
        entry = c[i] + spread_cost if is_b else c[i] - spread_cost
        sl = (min(l[i], l[i-1], l[i-2]) - sl_buffer) if is_b else (max(h[i], h[i-1], h[i-2]) + sl_buffer)
        sl_dist = abs(entry - sl)
        if sl_dist <= 0.40 or sl_dist >= 25.0:
            continue

        target_2r = entry + (sl_dist * 2.0) if is_b else entry - (sl_dist * 2.0)
        last_trade_bar = i

        # 1. Baseline: Fixed 1:2 R:R
        res_baseline = None
        for step in range(1, 25):
            fh, fl = h[i + step], l[i + step]
            if is_b:
                if fl <= sl:
                    res_baseline = -1.0
                    break
                elif fh >= target_2r:
                    res_baseline = 2.0
                    break
            else:
                if fh >= sl:
                    res_baseline = -1.0
                    break
                elif fl <= target_2r:
                    res_baseline = 2.0
                    break
        if res_baseline is None:
            res_baseline = 2.0 if ((c[i+24] - entry) > 0 if is_b else (entry - c[i+24]) > 0) else -1.0
        results['baseline_fixed_2r'].append(res_baseline)

        # 2. Scenario 1: Half-SL Trail after 2R (trail dist = 0.5 * sl_dist)
        res_scen1 = None
        hit_2r = False
        peak_p = entry
        trail_sl = sl

        for step in range(1, max_hold_bars):
            fh, fl = h[i + step], l[i + step]
            if is_b:
                if not hit_2r:
                    if fl <= sl:
                        res_scen1 = -1.0
                        break
                    elif fh >= target_2r:
                        hit_2r = True
                        peak_p = fh
                        trail_sl = max(entry + 1.5 * sl_dist, peak_p - 0.5 * sl_dist)
                else:
                    if fh > peak_p:
                        peak_p = fh
                        trail_sl = max(trail_sl, peak_p - 0.5 * sl_dist)
                    if fl <= trail_sl:
                        # stopped out by trailing SL
                        res_scen1 = (trail_sl - entry) / sl_dist
                        break
            else:
                if not hit_2r:
                    if fh >= sl:
                        res_scen1 = -1.0
                        break
                    elif fl <= target_2r:
                        hit_2r = True
                        peak_p = fl
                        trail_sl = min(entry - 1.5 * sl_dist, peak_p + 0.5 * sl_dist)
                else:
                    if fl < peak_p:
                        peak_p = fl
                        trail_sl = min(trail_sl, peak_p + 0.5 * sl_dist)
                    if fh >= trail_sl:
                        res_scen1 = (entry - trail_sl) / sl_dist
                        break

        if res_scen1 is None:
            c_exit = c[i + max_hold_bars - 1]
            diff = (c_exit - entry) if is_b else (entry - c_exit)
            res_scen1 = diff / sl_dist
        results['scenario_1_half_trail'].append(res_scen1)

        # 3. Scenario 2: Full-SL Trail after 2R (trail dist = 1.0 * sl_dist)
        res_scen2 = None
        hit_2r_scen2 = False
        peak_p = entry
        trail_sl = sl

        for step in range(1, max_hold_bars):
            fh, fl = h[i + step], l[i + step]
            if is_b:
                if not hit_2r_scen2:
                    if fl <= sl:
                        res_scen2 = -1.0
                        break
                    elif fh >= target_2r:
                        hit_2r_scen2 = True
                        peak_p = fh
                        trail_sl = max(entry + 1.0 * sl_dist, peak_p - 1.0 * sl_dist)
                else:
                    if fh > peak_p:
                        peak_p = fh
                        trail_sl = max(trail_sl, peak_p - 1.0 * sl_dist)
                    if fl <= trail_sl:
                        res_scen2 = (trail_sl - entry) / sl_dist
                        break
            else:
                if not hit_2r_scen2:
                    if fh >= sl:
                        res_scen2 = -1.0
                        break
                    elif fl <= target_2r:
                        hit_2r_scen2 = True
                        peak_p = fl
                        trail_sl = min(entry - 1.0 * sl_dist, peak_p + 1.0 * sl_dist)
                else:
                    if fl < peak_p:
                        peak_p = fl
                        trail_sl = min(trail_sl, peak_p + 1.0 * sl_dist)
                    if fh >= trail_sl:
                        res_scen2 = (entry - trail_sl) / sl_dist
                        break

        if res_scen2 is None:
            c_exit = c[i + max_hold_bars - 1]
            diff = (c_exit - entry) if is_b else (entry - c_exit)
            res_scen2 = diff / sl_dist
        results['scenario_2_full_trail'].append(res_scen2)

    print(f"\n================================================================================")
    print(f"TRAILING SL EXPERIMENT: {dataset_name}")
    print(f"================================================================================")
    print(f"{'Strategy / Scenario':<32} | {'Trades':<7} | {'Win Rate':<10} | {'Net Return (R)':<15} | {'Avg Win':<9} | {'Max Win'}")
    print("-" * 88)

    labels = {
        'baseline_fixed_2r': 'Baseline: Fixed 1:2 R:R',
        'scenario_1_half_trail': 'Scenario 1: Half-SL Trail (0.5x)',
        'scenario_2_full_trail': 'Scenario 2: Full-SL Trail (1.0x)'
    }

    for m in modes:
        arr = np.array(results[m])
        tot = len(arr)
        wins = np.sum(arr > 0)
        wr = (wins / tot * 100) if tot > 0 else 0
        net_r = np.sum(arr)
        avg_w = np.mean(arr[arr > 0]) if wins > 0 else 0
        max_w = np.max(arr) if len(arr) > 0 else 0
        print(f"{labels[m]:<32} | {tot:<7} | {wr:6.2f}%    | {net_r:+8.1f}R       | +{avg_w:4.2f}R    | +{max_w:4.1f}R")
    print("=" * 88)

if __name__ == "__main__":
    evaluate_trailing(raw_2026_5m, "Current Year 2026 (5M Dataset)")
    evaluate_trailing(raw_5y_5m, "5-Year Historical Dataset (2021 - 2025, 5M)")
