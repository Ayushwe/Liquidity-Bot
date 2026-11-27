import os
import time
import numpy as np
import pandas as pd
from luxalgo_smc_engine import LuxAlgoSMCEngine

def test_luxalgo_smc():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_2026_dir = os.path.join(base_dir, "data", "raw_2026")
    raw_5y_dir = os.path.join(base_dir, "data", "raw")

    print("=================================================================")
    print("TESTING LUXALGO SMART MONEY CONCEPTS (SMC) ENGINE ON GOLD 5M")
    print("=================================================================")

    # 1. Load 2026 5M data
    df_2026 = pd.read_csv(os.path.join(raw_2026_dir, "XAUUSD_2026_5m.csv"))
    df_2026['Datetime'] = pd.to_datetime(df_2026['Datetime'])
    df_2026 = df_2026.set_index('Datetime').sort_index()

    print(f"Loaded 2026 5M data: {len(df_2026):,} bars")

    engine = LuxAlgoSMCEngine(swing_length=50, internal_length=5, eq_threshold=0.1, fvg_min_mult=0.4)
    res_2026 = engine.process(df_2026)

    df_events = res_2026['events']
    df_obs = res_2026['order_blocks']
    df_fvgs = res_2026['fvgs']

    print(f"\nLuxAlgo SMC Structures Identified in 2026:")
    print(f"  * Total Structure Breaks (BOS / CHoCH): {len(df_events):,}")
    print(f"  * Total Order Blocks Formed            : {len(df_obs):,}")
    print(f"  * Total Fair Value Gaps (FVG) Formed   : {len(df_fvgs):,}")

    # Check Structure Break Breakdown
    if not df_events.empty:
        print("\nStructure Breakdown:")
        for t, cnt in df_events['type'].value_counts().items():
            print(f"  - {t:10s}: {cnt:4d}")

    # -----------------------------------------------------------------
    # COMPLETE SMC TRADE EXECUTION SIMULATION:
    # Pattern: Liquidity Sweep -> iCHoCH (Shift) -> Order Block Retracement Entry
    # -----------------------------------------------------------------
    print("\nSimulating Pro SMC Strategy: Liquidity Sweep -> iCHoCH -> Order Block Retracement...")

    highs = df_2026['high'].values
    lows = df_2026['low'].values
    closes = df_2026['close'].values
    times = df_2026.index
    n = len(df_2026)

    trades = []
    
    # Iterate through detected iCHoCH events
    ichoch_events = df_events[df_events['type'] == 'iCHoCH'].copy()
    
    for _, ev in ichoch_events.iterrows():
        ev_bar = ev['bar_idx']
        bias = ev['bias']
        ev_time = ev['timestamp']
        
        # Look for corresponding Order Block formed at this iCHoCH
        matching_obs = df_obs[(df_obs['bias'] == bias) & (df_obs['bar_idx'] <= ev_bar) & (df_obs['bar_idx'] >= ev_bar - 15)]
        if matching_obs.empty:
            continue
            
        ob = matching_obs.iloc[-1]
        
        # Setup Trade Details
        if bias == "BULLISH":
            # For Bullish iCHoCH: We want to BUY at Order Block top (retrace to OB)
            limit_entry = ob['top']
            sl = ob['bottom'] - 0.50  # SL below Order Block
            sl_dist = limit_entry - sl
            if sl_dist <= 0.50 or sl_dist >= 15.0:
                continue
            tp = limit_entry + (sl_dist * 2.0)  # 1:2 R:R
            
            # Check if price retraces to limit_entry in next 15 bars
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
                
            # Simulate forward from fill_bar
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
                trades.append({
                    "timestamp": times[fill_bar],
                    "bias": bias,
                    "entry": limit_entry,
                    "sl": sl,
                    "tp": tp,
                    "outcome": outcome
                })

        else:
            # For Bearish iCHoCH: We want to SELL at Order Block bottom
            limit_entry = ob['bottom']
            sl = ob['top'] + 0.50  # SL above Order Block
            sl_dist = sl - limit_entry
            if sl_dist <= 0.50 or sl_dist >= 15.0:
                continue
            tp = limit_entry - (sl_dist * 2.0)  # 1:2 R:R
            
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
                trades.append({
                    "timestamp": times[fill_bar],
                    "bias": bias,
                    "entry": limit_entry,
                    "sl": sl,
                    "tp": tp,
                    "outcome": outcome
                })

    df_trades = pd.DataFrame(trades)
    print(f"\n========================================================")
    print(f"LUXALGO SMC STRATEGY PERFORMANCE (1:2 R:R, REALISTIC)")
    print(f"========================================================")
    
    if not df_trades.empty:
        total_executed = len(df_trades)
        wins = (df_trades['outcome'] == 1).sum()
        losses = (df_trades['outcome'] == 0).sum()
        wr = (wins / total_executed) * 100
        pf = (wins * 2.0) / (losses * 1.0) if losses > 0 else 0
        
        print(f"Total SMC Trades Executed: {total_executed}")
        print(f"Wins: {wins} | Losses: {losses}")
        print(f"Win Rate: {wr:.1f}%")
        print(f"Profit Factor (at 1:2 R:R): {pf:.2f}")

        # Account Balance Simulation ($100 starting, 2% & 5% risk)
        def sim_pnl(risk):
            bal = 100.0
            peak = 100.0
            max_dd = 0.0
            for _, tr in df_trades.iterrows():
                pnl = (risk * 2.0) if tr['outcome'] == 1 else -risk
                bal += pnl
                if bal > peak:
                    peak = bal
                dd = peak - bal
                if dd > max_dd:
                    max_dd = dd
            return bal, peak, (max_dd / peak)*100
            
        b2, p2, dd2 = sim_pnl(2.0)
        b5, p5, dd5 = sim_pnl(5.0)
        print(f"\nCapital Growth ($100 Start):")
        print(f"  * 2% Risk ($2/trade): Final = ${b2:.2f} (Peak: ${p2:.2f}, Max DD: {dd2:.1f}%)")
        print(f"  * 5% Risk ($5/trade): Final = ${b5:.2f} (Peak: ${p5:.2f}, Max DD: {dd5:.1f}%)")
    else:
        print("No trades matched criteria.")

if __name__ == "__main__":
    test_luxalgo_smc()
