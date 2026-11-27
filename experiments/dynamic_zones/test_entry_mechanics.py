import os
import pandas as pd
import numpy as np
from candidate_zone_extractor import CandidateZoneExtractor

def test_entry_mechanics():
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
    for i in range(200, len(df_5m) - 30):
        t = timestamps[i]
        c_atr = atr_vals[i]
        if last_update is None or (t - last_update).total_seconds() >= 1800:
            c_res = extractor.build_active_zones_at_time(t, all_candidate_levels, c_atr, "RESISTANCE")
            c_sup = extractor.build_active_zones_at_time(t, all_candidate_levels, c_atr, "SUPPORT")
            last_update = t
        cached_zones[i] = (c_res, c_sup)

    # Compare 3 Entry Mechanics on the same Zone Sweeps:
    # 1. Market Close Entry (Current naive approach)
    # 2. 50% Wick Limit Order Entry (Better price & smaller SL)
    # 3. Confirmation Bar Entry (Next candle must close in sweep direction)
    
    print("\n========================================================")
    print("COMPARING ENTRY MECHANICS ON DYNAMIC ZONE SWEEPS (R:R 1:1.5)")
    print("========================================================")

    for entry_mode in ["MARKET_CLOSE", "50_PERCENT_LIMIT", "CONFIRMATION_BAR"]:
        wins, losses, missed = 0, 0, 0
        last_trade_bar = -999

        for i in range(200, len(df_5m) - 30):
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

            # Check Short Sweep
            trade = None
            for z in c_res:
                if z['confluence_count'] >= 2:
                    if c_h > z['zone_top'] and c_c <= z['zone_top']:
                        if (c_h - max(c_o, c_c)) / c_rng >= 0.40:
                            # Candidate Short Sweep
                            trade = ("SHORT", i, c_h, c_l, c_c, c_atr)
                            break

            # Check Long Sweep
            if trade is None:
                for z in c_sup:
                    if z['confluence_count'] >= 2:
                        if c_l < z['zone_bottom'] and c_c >= z['zone_bottom']:
                            if (min(c_o, c_c) - c_l) / c_rng >= 0.40:
                                trade = ("LONG", i, c_h, c_l, c_c, c_atr)
                                break

            if trade is None:
                continue

            ttype, bar_i, sw_h, sw_l, sw_c, sw_atr = trade

            # Determine Entry and SL based on entry_mode
            if entry_mode == "MARKET_CLOSE":
                entry = (sw_c - 0.30) if ttype == "SHORT" else (sw_c + 0.30)
                sl = (sw_h + 0.2 * sw_atr) if ttype == "SHORT" else (sw_l - 0.2 * sw_atr)
                start_step = 1
            elif entry_mode == "50_PERCENT_LIMIT":
                # Limit order at 50% of the rejection wick
                if ttype == "SHORT":
                    limit_price = sw_c + 0.5 * (sw_h - sw_c)
                    entry = limit_price - 0.30
                    sl = sw_h + (0.2 * sw_atr)
                else:
                    limit_price = sw_c - 0.5 * (sw_c - sw_l)
                    entry = limit_price + 0.30
                    sl = sw_l - (0.2 * sw_atr)

                # Check if limit was filled in next 3 candles
                filled = False
                for step in range(1, 4):
                    if ttype == "SHORT" and highs[bar_i + step] >= limit_price:
                        filled = True
                        start_step = step
                        break
                    elif ttype == "LONG" and lows[bar_i + step] <= limit_price:
                        filled = True
                        start_step = step
                        break
                if not filled:
                    missed += 1
                    continue
            elif entry_mode == "CONFIRMATION_BAR":
                # Next candle must close in our direction
                next_c = closes[bar_i + 1]
                next_o = opens[bar_i + 1]
                if ttype == "SHORT" and next_c < next_o:
                    entry = next_c - 0.30
                    sl = sw_h + (0.2 * sw_atr)
                    start_step = 2
                elif ttype == "LONG" and next_c > next_o:
                    entry = next_c + 0.30
                    sl = sw_l - (0.2 * sw_atr)
                    start_step = 2
                else:
                    missed += 1
                    continue

            # Simulate outcome with 1:1.5 R:R
            sl_dist = abs(entry - sl)
            if sl_dist <= 0.20:
                continue
            tp_dist = sl_dist * 1.5
            tp = (entry - tp_dist) if ttype == "SHORT" else (entry + tp_dist)

            outcome = -1
            for step in range(start_step, start_step + 24):
                if bar_i + step >= len(highs):
                    break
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
                last_trade_bar = bar_i
            elif outcome == 0:
                losses += 1
                last_trade_bar = bar_i

        tot = wins + losses
        wr = (wins / tot) * 100 if tot > 0 else 0
        pf = (wins * 1.5) / (losses * 1.0) if losses > 0 else 0
        print(f"Mode: {entry_mode:<18s} | Executed: {tot:4d} (Missed: {missed:3d}) | Win Rate: {wr:5.1f}% | Profit Factor: {pf:.2f}")

if __name__ == "__main__":
    test_entry_mechanics()
