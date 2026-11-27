import os
import pandas as pd
import numpy as np
from candidate_zone_extractor import CandidateZoneExtractor

def test_true_sweep_condition():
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

    # Strict True Sweep Detection:
    # 1. Price MUST breach beyond the zone boundary (penetrate the liquidity pool)
    # 2. Candle MUST close back inside the zone (False Breakout / Liquidity Grab)
    # 3. Minimum wick ratio >= 40% (Solid rejection pinbar)
    
    events = []
    cached_res_zones = []
    cached_sup_zones = []
    last_update = None

    for i in range(200, len(df_5m) - 24):
        t = timestamps[i]
        c_high = highs[i]
        c_low = lows[i]
        c_open = opens[i]
        c_close = closes[i]
        c_atr = atr_vals[i]

        if c_atr <= 0.05:
            continue

        if last_update is None or (t - last_update).total_seconds() >= 1800:
            cached_res_zones = extractor.build_active_zones_at_time(t, all_candidate_levels, c_atr, "RESISTANCE")
            cached_sup_zones = extractor.build_active_zones_at_time(t, all_candidate_levels, c_atr, "SUPPORT")
            last_update = t

        candle_range = max(c_high - c_low, 0.01)

        # Check Short True Sweep (Breaches above zone_top, closes back below zone_top)
        for z in cached_res_zones:
            if z['confluence_count'] >= 1:
                # Penetrated above zone top
                if c_high > z['zone_top'] and c_close <= z['zone_top']:
                    upper_wick = c_high - max(c_open, c_close)
                    if (upper_wick / candle_range) >= 0.40:
                        events.append({
                            "timestamp": t,
                            "trade_type": "SHORT",
                            "entry": c_close - 0.30,
                            "sl": c_high + (0.15 * c_atr),
                            "zone_top": z['zone_top'],
                            "bar_idx": i,
                            "atr": c_atr
                        })
                        break

        # Check Long True Sweep (Breaches below zone_bottom, closes back above zone_bottom)
        for z in cached_sup_zones:
            if z['confluence_count'] >= 1:
                # Penetrated below zone bottom
                if c_low < z['zone_bottom'] and c_close >= z['zone_bottom']:
                    lower_wick = min(c_open, c_close) - c_low
                    if (lower_wick / candle_range) >= 0.40:
                        events.append({
                            "timestamp": t,
                            "trade_type": "LONG",
                            "entry": c_close + 0.30,
                            "sl": c_low - (0.15 * c_atr),
                            "zone_bottom": z['zone_bottom'],
                            "bar_idx": i,
                            "atr": c_atr
                        })
                        break

    print(f"Total Strict True Sweep Events Found: {len(events)}")
    
    # Evaluate Outcomes sequentially with 1:1 and 1:1.5 R:R
    for rr in [1.0, 1.2, 1.5]:
        wins = 0
        losses = 0
        for ev in events:
            idx = ev['bar_idx']
            entry = ev['entry']
            sl = ev['sl']
            atr = ev['atr']
            ttype = ev['trade_type']
            sl_dist = abs(entry - sl)
            tp_dist = sl_dist * rr
            tp = (entry - tp_dist) if ttype == "SHORT" else (entry + tp_dist)

            outcome = -1
            for step in range(1, 25):
                fh = highs[idx + step]
                fl = lows[idx + step]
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
                # time exit
                last_c = closes[idx + 24]
                pnl = (entry - last_c) if ttype == "SHORT" else (last_c - entry)
                if pnl > 0:
                    wins += 1
                else:
                    losses += 1

        tot = wins + losses
        wr = (wins / tot) * 100 if tot > 0 else 0
        # Profit Factor
        gross_p = wins * rr
        gross_l = losses * 1.0
        pf = gross_p / gross_l if gross_l > 0 else 0
        print(f"R:R = 1:{rr:<3.1f} | Trades: {tot} ({tot / 45:.1f}/day) | Win Rate: {wr:5.1f}% | Profit Factor: {pf:.2f}")

if __name__ == "__main__":
    test_true_sweep_condition()
