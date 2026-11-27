import os
import pandas as pd
import numpy as np
from candidate_zone_extractor import CandidateZoneExtractor

def test_confluence_filters():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_2026 = os.path.join(base_dir, "data", "raw_2026")

    df_5m = pd.read_csv(os.path.join(raw_2026, "XAUUSD_2026_5m.csv"))
    df_5m['Datetime'] = pd.to_datetime(df_5m['Datetime'])
    df_5m = df_5m.set_index('Datetime').sort_index()

    df_15m = pd.read_csv(os.path.join(raw_2026, "XAUUSD_2026_15m.csv"))
    df_15m['Datetime'] = pd.to_datetime(df_15m['Datetime'])
    df_15m = df_15m.set_index('Datetime').sort_index()

    df_h1 = pd.read_csv(os.path.join(raw_2026, "XAUUSD_2026_1h.csv"))
    df_h1['Datetime'] = pd.to_datetime(df_h1['Datetime'])
    df_h1 = df_h1.set_index('Datetime').sort_index()

    extractor = CandidateZoneExtractor()
    atr_5m = extractor.calculate_atr(df_5m)

    pivots_15m = extractor.extract_pivots_zero_lookahead(df_15m, k_values=[3, 5], source_name='15M')
    pivots_h1 = extractor.extract_pivots_zero_lookahead(df_h1, k_values=[2, 3, 5], source_name='H1')
    sessions = extractor.extract_session_and_daily_levels(df_5m)
    all_candidate_levels = pivots_15m + pivots_h1 + sessions

    highs = df_5m['high'].values
    lows = df_5m['low'].values
    opens = df_5m['open'].values
    closes = df_5m['close'].values
    atr_vals = atr_5m.values
    timestamps = df_5m.index

    # Pre-cache zones
    cached_zones = {}
    last_update = None
    c_res, c_sup = [], []
    for i in range(200, len(df_5m) - 24):
        t = timestamps[i]
        c_atr = atr_vals[i]
        if last_update is None or (t - last_update).total_seconds() >= 1800:
            c_res = extractor.build_active_zones_at_time(t, all_candidate_levels, c_atr, "RESISTANCE")
            c_sup = extractor.build_active_zones_at_time(t, all_candidate_levels, c_atr, "SUPPORT")
            last_update = t
        cached_zones[i] = (c_res, c_sup)

    print(f"\n========================================================")
    print(f"EVALUATING CONFLUENCE THRESHOLDS (1:1.2 R:R, $0.30 SPREAD)")
    print(f"========================================================")
    print(f"{'Min Confluence':>15} | {'Trades':>8} | {'Trades/Day':>11} | {'Win Rate':>9} | {'Profit Factor':>13}")
    print("-" * 65)

    for min_c in [1, 2, 3, 4]:
        events = []
        last_trade_bar = -999
        for i in range(200, len(df_5m) - 24):
            # Enforce 30-min minimum gap between trades (embargo)
            if i < last_trade_bar + 6:
                continue

            t = timestamps[i]
            c_h = highs[i]
            c_l = lows[i]
            c_o = opens[i]
            c_c = closes[i]
            c_atr = atr_vals[i]
            c_res, c_sup = cached_zones[i]
            c_rng = max(c_h - c_l, 0.01)

            # Check Short
            taken = False
            for z in c_res:
                if z['confluence_count'] >= min_c:
                    if c_h > z['zone_top'] and c_c <= z['zone_top']:
                        if (c_h - max(c_o, c_c)) / c_rng >= 0.40:
                            events.append((i, "SHORT", c_c - 0.30, c_h + (0.15 * c_atr), c_atr))
                            last_trade_bar = i
                            taken = True
                            break
            if taken:
                continue

            # Check Long
            for z in c_sup:
                if z['confluence_count'] >= min_c:
                    if c_l < z['zone_bottom'] and c_c >= z['zone_bottom']:
                        if (min(c_o, c_c) - c_l) / c_rng >= 0.40:
                            events.append((i, "LONG", c_c + 0.30, c_l - (0.15 * c_atr), c_atr))
                            last_trade_bar = i
                            break

        # Evaluate outcomes for 1:1.2 R:R
        wins, losses = 0, 0
        rr = 1.2
        for bar_i, ttype, entry, sl, atr in events:
            sl_dist = abs(entry - sl)
            tp_dist = sl_dist * rr
            tp = (entry - tp_dist) if ttype == "SHORT" else (entry + tp_dist)
            outcome = -1
            for step in range(1, 25):
                fh = highs[bar_i + step]
                fl = lows[bar_i + step]
                if ttype == "SHORT":
                    if fh >= sl:
                        outcome = 0
                        break
                    elif fl <= tp:
                        outcome = 1
                        break
                else:
                    if fl <= sl:
                        outcome = 0
                        break
                    elif fh >= tp:
                        outcome = 1
                        break
            if outcome == 1:
                wins += 1
            elif outcome == 0:
                losses += 1
            else:
                last_c = closes[bar_i + 24]
                pnl = (entry - last_c) if ttype == "SHORT" else (last_c - entry)
                if pnl > 0:
                    wins += 1
                else:
                    losses += 1

        tot = wins + losses
        wr = (wins / tot) * 100 if tot > 0 else 0
        pf = (wins * rr) / (losses * 1.0) if losses > 0 else 0
        per_day = tot / 48.0
        print(f"{min_c:>15d} | {tot:>8d} | {per_day:>10.1f} | {wr:>8.1f}% | {pf:>13.2f}")

if __name__ == "__main__":
    test_confluence_filters()
