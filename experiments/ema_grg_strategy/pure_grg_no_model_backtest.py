import os
import pandas as pd
import numpy as np

def run_pure_grg_no_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_2026_5m = os.path.join(base_dir, "data", "raw_2026", "XAUUSD_2026_5m.csv")

    print("=================================================================")
    print("PURE PATTERN BACKTEST: 9/20 EMA RETEST + GRG / RGR (NO ML MODEL)")
    print("=================================================================")
    print("Rule: Trade EVERY single valid GRG / RGR pattern strictly as defined by user.")
    print("Zero Machine Learning filters. Pure mechanical Price Action execution.")

    df_5m = pd.read_csv(raw_2026_5m)
    df_5m['Datetime'] = pd.to_datetime(df_5m['Datetime'])
    df_5m = df_5m.set_index('Datetime').sort_index()

    c = df_5m['close']
    h = df_5m['high']
    l = df_5m['low']
    o = df_5m['open']

    ema9 = c.ewm(span=9, adjust=False).mean().values
    ema20 = c.ewm(span=20, adjust=False).mean().values
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=1).mean().values

    closes = c.values
    highs = h.values
    lows = l.values
    opens = o.values
    times = df_5m.index
    n = len(df_5m)

    spread_cost = 0.30

    print(f"\nData Period: {times[0]} to {times[-1]} ({len(df_5m):,} 5M bars)")

    # Test across multiple Risk:Reward ratios
    for rr in [1.0, 1.2, 1.5, 2.0]:
        trades = []
        last_trade_bar = -999

        for i in range(100, n - 25):
            # If a trade is currently open, don't open another until 3 bars later
            if i < last_trade_bar + 3:
                continue

            c_atr = atr[i]
            if c_atr <= 0.05:
                continue

            # EXACT USER RULE:
            # BUY: 9 EMA > 20 EMA, Green (i-2), Red (i-1 dipping to 9 EMA), Green (i closing above high of i-1)
            is_grg_buy = (
                (ema9[i] > ema20[i]) and
                (closes[i-2] > opens[i-2]) and
                (closes[i-1] < opens[i-1]) and
                (lows[i-1] <= ema9[i-1] + 0.20 * c_atr) and
                (closes[i] > opens[i]) and
                (closes[i] > highs[i-1])
            )

            # SELL: 9 EMA < 20 EMA, Red (i-2), Green (i-1 rallying to 9 EMA), Red (i closing below low of i-1)
            is_rgr_sell = (
                (ema9[i] < ema20[i]) and
                (closes[i-2] < opens[i-2]) and
                (closes[i-1] > opens[i-1]) and
                (highs[i-1] >= ema9[i-1] - 0.20 * c_atr) and
                (closes[i] < opens[i]) and
                (closes[i] < lows[i-1])
            )

            if not (is_grg_buy or is_rgr_sell):
                continue

            trade_type = "LONG" if is_grg_buy else "SHORT"

            if trade_type == "LONG":
                entry = closes[i] + spread_cost  # buy at ask
                sl = lows[i-1] - (0.15 * c_atr)  # SL below pullback candle
                sl_dist = entry - sl
                if sl_dist <= 0.40 or sl_dist >= 15.0:
                    continue
                tp = entry + (sl_dist * rr)

                outcome = -1
                bars_held = 0
                for step in range(1, 25):
                    fh = highs[i + step]
                    fl = lows[i + step]
                    bars_held = step
                    if fl <= sl:
                        outcome = 0
                        break
                    elif fh >= tp:
                        outcome = 1
                        break
                if outcome == -1:
                    last_c = closes[i + 24]
                    outcome = 1 if (last_c - entry) > 0 else 0

                trades.append({
                    "timestamp": times[i],
                    "type": "LONG",
                    "entry": entry,
                    "sl": sl,
                    "tp": tp,
                    "sl_dist": sl_dist,
                    "outcome": outcome,
                    "bars_held": bars_held
                })
                last_trade_bar = i

            else:
                entry = closes[i] - spread_cost  # sell at bid
                sl = highs[i-1] + (0.15 * c_atr)  # SL above pullback candle
                sl_dist = sl - entry
                if sl_dist <= 0.40 or sl_dist >= 15.0:
                    continue
                tp = entry - (sl_dist * rr)

                outcome = -1
                bars_held = 0
                for step in range(1, 25):
                    fh = highs[i + step]
                    fl = lows[i + step]
                    bars_held = step
                    if fh >= sl:
                        outcome = 0
                        break
                    elif fl <= tp:
                        outcome = 1
                        break
                if outcome == -1:
                    last_c = closes[i + 24]
                    outcome = 1 if (entry - last_c) > 0 else 0

                trades.append({
                    "timestamp": times[i],
                    "type": "SHORT",
                    "entry": entry,
                    "sl": sl,
                    "tp": tp,
                    "sl_dist": sl_dist,
                    "outcome": outcome,
                    "bars_held": bars_held
                })
                last_trade_bar = i

        df_res = pd.DataFrame(trades)
        tot = len(df_res)
        wins = (df_res['outcome'] == 1).sum()
        losses = tot - wins
        wr = (wins / tot) * 100 if tot > 0 else 0
        pf = (wins * rr) / (losses * 1.0) if losses > 0 else 0

        # Simulate Account Balances
        def sim_bal(start_bal, risk):
            bal = float(start_bal)
            peak = float(start_bal)
            max_dd = 0.0
            blown = False
            for _, r in df_res.iterrows():
                if bal <= risk:
                    blown = True
                    break
                pnl = (risk * rr) if r['outcome'] == 1 else -risk
                bal += pnl
                if bal > peak:
                    peak = bal
                dd = peak - bal
                if dd > max_dd:
                    max_dd = dd
            status = f"${bal:.2f} ({bal-start_bal:+.1f}$)" if not blown else "BLOWN ❌"
            return status, max_dd

        res_100_2, dd_100_2 = sim_bal(100.0, 2.0)
        res_100_5, dd_100_5 = sim_bal(100.0, 5.0)
        res_1k, dd_1k = sim_bal(1000.0, 20.0)

        print(f"\n========================================================")
        print(f"CONFIGURATION: RISK-TO-REWARD = 1:{rr:.1f}")
        print(f"========================================================")
        print(f"Total Trades Taken : {tot} (~{tot/48:.1f} trades/day)")
        print(f"Wins: {wins} | Losses: {losses}")
        print(f"Win Rate           : {wr:.1f}%")
        print(f"Profit Factor      : {pf:.2f}")
        print(f"Net PnL Results (After $0.30 Spread):")
        print(f"  * $100 Start (2% Risk / $2 trade)  : {res_100_2}")
        print(f"  * $100 Start (5% Risk / $5 trade)  : {res_100_5}")
        print(f"  * $1,000 Start (2% Risk / $20 trade): {res_1k}")

        # If R:R is 1:1.0 or 1:1.5, show Month-by-Month breakdown
        if rr in [1.0, 1.5]:
            df_res['month'] = df_res['timestamp'].dt.strftime('%B %Y')
            print(f"\nMonth-by-Month Breakdown (1:{rr:.1f} R:R):")
            print(f"{'Month':<16} | {'Trades':>6} | {'Wins':>5} | {'Losses':>6} | {'Win Rate':>8} | {'Net Return ($100 @ 5%)':>22}")
            print("-" * 75)
            for m, grp in df_res.groupby('month', sort=False):
                m_tot = len(grp)
                m_w = (grp['outcome'] == 1).sum()
                m_l = m_tot - m_w
                m_wr = (m_w / m_tot) * 100
                m_pnl = (m_w * 5.0 * rr) - (m_l * 5.0)
                print(f"{m:<16} | {m_tot:>6d} | {m_w:>5d} | {m_l:>6d} | {m_wr:>7.1f}% | {m_pnl:>+20.2f}$")

if __name__ == "__main__":
    run_pure_grg_no_model()
