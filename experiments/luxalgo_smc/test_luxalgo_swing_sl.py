import os
import numpy as np
import pandas as pd
from luxalgo_smc_engine import LuxAlgoSMCEngine

def test_luxalgo_swing_sl():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_2026_dir = os.path.join(base_dir, "data", "raw_2026")

    df_2026 = pd.read_csv(os.path.join(raw_2026_dir, "XAUUSD_2026_5m.csv"))
    df_2026['Datetime'] = pd.to_datetime(df_2026['Datetime'])
    df_2026 = df_2026.set_index('Datetime').sort_index()

    engine = LuxAlgoSMCEngine(swing_length=50, internal_length=5, eq_threshold=0.1, fvg_min_mult=0.4)
    res_2026 = engine.process(df_2026)

    df_events = res_2026['events']
    df_obs = res_2026['order_blocks']

    # Session & Daily Liquidity
    daily_groups = df_2026.groupby(df_2026.index.date)
    days = list(daily_groups.groups.keys())
    htf_liquidity = []
    
    for idx in range(1, len(days)):
        p_data = daily_groups.get_group(days[idx - 1])
        c_midnight = pd.Timestamp(days[idx])
        htf_liquidity.append({"time": c_midnight, "price": p_data['high'].max(), "type": "PDH"})
        htf_liquidity.append({"time": c_midnight, "price": p_data['low'].min(), "type": "PDL"})

    for day in days:
        d_data = daily_groups.get_group(day)
        asian = d_data[(d_data.index.hour >= 0) & (d_data.index.hour < 7)]
        if len(asian) >= 6:
            c_0700 = asian.index[-1] + pd.Timedelta(minutes=5)
            htf_liquidity.append({"time": c_0700, "price": asian['high'].max(), "type": "Asia_High"})
            htf_liquidity.append({"time": c_0700, "price": asian['low'].min(), "type": "Asia_Low"})

    highs = df_2026['high'].values
    lows = df_2026['low'].values
    closes = df_2026['close'].values
    times = df_2026.index
    n = len(df_2026)

    ichoch_events = df_events[df_events['type'] == 'iCHoCH'].copy()

    print("=================================================================")
    print("TESTING LUXALGO SMC WITH SWEEP EXTREME SL & BALANCED R:R")
    print("=================================================================")

    for rr in [1.0, 1.2, 1.5]:
        trades = []
        for _, ev in ichoch_events.iterrows():
            ev_bar = ev['bar_idx']
            bias = ev['bias']
            ev_time = ev['timestamp']

            # Window for sweep extreme
            sweep_window_h = highs[max(0, ev_bar - 20) : ev_bar]
            sweep_window_l = lows[max(0, ev_bar - 20) : ev_bar]

            active_htf = [x for x in htf_liquidity if x['time'] <= ev_time and (ev_time - x['time']).total_seconds() <= 86400]
            
            sweep_ok = False
            if bias == "BEARISH":
                for l in active_htf:
                    if l['type'] in ['Asia_High', 'PDH'] and np.max(sweep_window_h) >= l['price']:
                        sweep_ok = True
                        break
            else:
                for l in active_htf:
                    if l['type'] in ['Asia_Low', 'PDL'] and np.min(sweep_window_l) <= l['price']:
                        sweep_ok = True
                        break

            if not sweep_ok:
                continue

            matching_obs = df_obs[(df_obs['bias'] == bias) & (df_obs['bar_idx'] <= ev_bar) & (df_obs['bar_idx'] >= ev_bar - 15)]
            if matching_obs.empty:
                continue
            ob = matching_obs.iloc[-1]

            if bias == "BULLISH":
                limit_entry = ob['top'] + 0.30
                # Real SMC SL: Below the Sweep Low!
                sl = np.min(sweep_window_l) - 0.50
                sl_dist = limit_entry - sl
                if sl_dist <= 0.50 or sl_dist >= 20.0:
                    continue
                tp = limit_entry + (sl_dist * rr)

                filled = False
                fill_bar = 0
                for step in range(1, 16):
                    if ev_bar + step >= n:
                        break
                    if lows[ev_bar + step] <= limit_entry:
                        filled = True
                        fill_bar = ev_bar + step
                        break
                if not filled:
                    continue

                outcome = -1
                for step in range(1, 36):
                    if fill_bar + step >= n:
                        break
                    fh = highs[fill_bar + step]
                    fl = lows[fill_bar + step]
                    if fl <= sl:
                        outcome = 0
                        break
                    elif fh >= tp:
                        outcome = 1
                        break
                if outcome != -1:
                    trades.append(outcome)

            else:
                limit_entry = ob['bottom'] - 0.30
                # Real SMC SL: Above the Sweep High!
                sl = np.max(sweep_window_h) + 0.50
                sl_dist = sl - limit_entry
                if sl_dist <= 0.50 or sl_dist >= 20.0:
                    continue
                tp = limit_entry - (sl_dist * rr)

                filled = False
                fill_bar = 0
                for step in range(1, 16):
                    if ev_bar + step >= n:
                        break
                    if highs[ev_bar + step] >= limit_entry:
                        filled = True
                        fill_bar = ev_bar + step
                        break
                if not filled:
                    continue

                outcome = -1
                for step in range(1, 36):
                    if fill_bar + step >= n:
                        break
                    fh = highs[fill_bar + step]
                    fl = lows[fill_bar + step]
                    if fh >= sl:
                        outcome = 0
                        break
                    elif fl <= tp:
                        outcome = 1
                        break
                if outcome != -1:
                    trades.append(outcome)

        tot = len(trades)
        wins = sum(trades)
        losses = tot - wins
        wr = (wins / tot) * 100 if tot > 0 else 0
        pf = (wins * rr) / (losses * 1.0) if losses > 0 else 0
        print(f"R:R = 1:{rr:<3.1f} | Trades: {tot:2d} | Wins: {wins:2d} | Losses: {losses:2d} | Win Rate: {wr:5.1f}% | Profit Factor: {pf:.2f}")

if __name__ == "__main__":
    test_luxalgo_swing_sl()
