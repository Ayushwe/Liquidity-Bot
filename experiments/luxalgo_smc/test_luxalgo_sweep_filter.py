import os
import time
import numpy as np
import pandas as pd
from luxalgo_smc_engine import LuxAlgoSMCEngine

def test_luxalgo_with_liquidity_sweep():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_2026_dir = os.path.join(base_dir, "data", "raw_2026")

    df_2026 = pd.read_csv(os.path.join(raw_2026_dir, "XAUUSD_2026_5m.csv"))
    df_2026['Datetime'] = pd.to_datetime(df_2026['Datetime'])
    df_2026 = df_2026.set_index('Datetime').sort_index()

    # 1. Run LuxAlgo Engine
    engine = LuxAlgoSMCEngine(swing_length=50, internal_length=5, eq_threshold=0.1, fvg_min_mult=0.4)
    res_2026 = engine.process(df_2026)

    df_events = res_2026['events']
    df_obs = res_2026['order_blocks']

    # 2. Extract HTF Session & Daily Liquidity (Asian Range & PDH/PDL)
    daily_groups = df_2026.groupby(df_2026.index.date)
    days = list(daily_groups.groups.keys())
    htf_liquidity = []
    
    for idx in range(1, len(days)):
        prev_d = days[idx - 1]
        curr_d = days[idx]
        p_data = daily_groups.get_group(prev_d)
        c_midnight = pd.Timestamp(curr_d)
        htf_liquidity.append({"time": c_midnight, "price": p_data['high'].max(), "type": "PDH"})
        htf_liquidity.append({"time": c_midnight, "price": p_data['low'].min(), "type": "PDL"})

    for day in days:
        d_data = daily_groups.get_group(day)
        asian = d_data[(d_data.index.hour >= 0) & (d_data.index.hour < 7)]
        if len(asian) >= 6:
            c_0700 = asian.index[-1] + pd.Timedelta(minutes=5)
            htf_liquidity.append({"time": c_0700, "price": asian['high'].max(), "type": "Asia_High"})
            htf_liquidity.append({"time": c_0700, "price": asian['low'].min(), "type": "Asia_Low"})

    print("=================================================================")
    print("TESTING LUXALGO SMC + HTF LIQUIDITY SWEEP FILTER")
    print("=================================================================")

    highs = df_2026['high'].values
    lows = df_2026['low'].values
    closes = df_2026['close'].values
    times = df_2026.index
    n = len(df_2026)

    # Filter iCHoCH: Must be preceded by a Sweep of PDH/PDL or Asia High/Low in previous 24 bars
    ichoch_events = df_events[df_events['type'] == 'iCHoCH'].copy()
    filtered_trades = []

    for _, ev in ichoch_events.iterrows():
        ev_bar = ev['bar_idx']
        bias = ev['bias']
        ev_time = ev['timestamp']

        # Check if HTF Liquidity was swept in bars [ev_bar - 24 : ev_bar]
        window_high = np.max(highs[max(0, ev_bar - 24) : ev_bar])
        window_low  = np.min(lows[max(0, ev_bar - 24) : ev_bar])

        active_htf = [x for x in htf_liquidity if x['time'] <= ev_time and (ev_time - x['time']).total_seconds() <= 86400]
        
        sweep_confirmed = False
        if bias == "BEARISH":
            # For Bearish iCHoCH: Price must have swept an Asian High or PDH!
            for l in active_htf:
                if l['type'] in ['Asia_High', 'PDH']:
                    if window_high >= l['price']:
                        sweep_confirmed = True
                        break
        else:
            # For Bullish iCHoCH: Price must have swept an Asian Low or PDL!
            for l in active_htf:
                if l['type'] in ['Asia_Low', 'PDL']:
                    if window_low <= l['price']:
                        sweep_confirmed = True
                        break

        if not sweep_confirmed:
            continue  # Discard iCHoCH that didn't sweep HTF liquidity!

        # Check matching Order Block
        matching_obs = df_obs[(df_obs['bias'] == bias) & (df_obs['bar_idx'] <= ev_bar) & (df_obs['bar_idx'] >= ev_bar - 15)]
        if matching_obs.empty:
            continue
        ob = matching_obs.iloc[-1]

        # Trade Execution with 1:1.5 R:R and $0.30 spread
        if bias == "BULLISH":
            limit_entry = ob['top'] + 0.30
            sl = ob['bottom'] - 0.50
            sl_dist = limit_entry - sl
            if sl_dist <= 0.50 or sl_dist >= 15.0:
                continue
            tp = limit_entry + (sl_dist * 1.5)

            # Check retracement fill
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
                filtered_trades.append({"timestamp": times[fill_bar], "bias": bias, "outcome": outcome})

        else:
            limit_entry = ob['bottom'] - 0.30
            sl = ob['top'] + 0.50
            sl_dist = sl - limit_entry
            if sl_dist <= 0.50 or sl_dist >= 15.0:
                continue
            tp = limit_entry - (sl_dist * 1.5)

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
                filtered_trades.append({"timestamp": times[fill_bar], "bias": bias, "outcome": outcome})

    df_filt = pd.DataFrame(filtered_trades)
    print(f"\nResults of LuxAlgo SMC + HTF Liquidity Sweep:")
    if not df_filt.empty:
        tot = len(df_filt)
        wins = (df_filt['outcome'] == 1).sum()
        losses = (df_filt['outcome'] == 0).sum()
        wr = (wins / tot) * 100
        pf = (wins * 1.5) / (losses * 1.0) if losses > 0 else 0
        print(f"Total Filtered Trades: {tot}")
        print(f"Wins: {wins} | Losses: {losses}")
        print(f"Win Rate: {wr:.1f}%")
        print(f"Profit Factor (at 1:1.5 R:R): {pf:.2f}")

        # Account Balance Simulation
        bal = 100.0
        peak = 100.0
        max_dd = 0.0
        for _, r in df_filt.iterrows():
            pnl = (5.0 * 1.5) if r['outcome'] == 1 else -5.0
            bal += pnl
            if bal > peak:
                peak = bal
            dd = peak - bal
            if dd > max_dd:
                max_dd = dd
        print(f"\nAccount Balance at 5% Risk ($5/trade): Final = ${bal:.2f} (Peak: ${peak:.2f}, Max DD: {(max_dd/peak)*100:.1f}%)")
    else:
        print("No trades found.")

if __name__ == "__main__":
    test_luxalgo_with_liquidity_sweep()
