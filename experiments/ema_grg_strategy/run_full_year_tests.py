import os
import pandas as pd
import numpy as np

def run_tests():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_2026_1h = os.path.join(base_dir, "data", "raw_2026", "XAUUSD_2026_1h.csv")
    raw_5y_5m = os.path.join(base_dir, "data", "raw", "XAUUSD_5Y_5m.csv")

    # =========================================================================
    # PART 1: FULL YEAR 2026 (JANUARY TO NOVEMBER 2026) ON 1H TIMEFRAME
    # =========================================================================
    print("=================================================================")
    print("PART 1: FULL YEAR 2026 (JANUARY - NOVEMBER 2026) ON 1H TIMEFRAME")
    print("=================================================================")
    df_2026_1h = pd.read_csv(raw_2026_1h)
    df_2026_1h['Datetime'] = pd.to_datetime(df_2026_1h['Datetime'])
    df_2026_1h = df_2026_1h.set_index('Datetime').sort_index()

    c = df_2026_1h['close']
    h = df_2026_1h['high']
    l = df_2026_1h['low']
    o = df_2026_1h['open']

    ema9 = c.ewm(span=9, adjust=False).mean().values
    ema20 = c.ewm(span=20, adjust=False).mean().values
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=1).mean().values

    closes = c.values
    highs = h.values
    lows = l.values
    opens = o.values
    times = df_2026_1h.index
    n = len(df_2026_1h)

    trades_1h = []
    spread_cost = 0.30
    rr = 1.5

    for i in range(50, n - 24):
        c_atr = atr[i]
        if c_atr <= 0.5:
            continue

        is_grg_buy = (
            (ema9[i] > ema20[i]) and
            (closes[i-2] > opens[i-2]) and
            (closes[i-1] < opens[i-1]) and
            (lows[i-1] <= ema9[i-1] + 0.20 * c_atr) and
            (closes[i] > opens[i]) and
            (closes[i] > highs[i-1])
        )

        is_rgr_sell = (
            (ema9[i] < ema20[i]) and
            (closes[i-2] < opens[i-2]) and
            (closes[i-1] > opens[i-1]) and
            (highs[i-1] >= ema9[i-1] - 0.20 * c_atr) and
            (closes[i] < opens[i]) and
            (closes[i] < lows[i-1])
        )

        if is_grg_buy:
            entry = closes[i] + spread_cost
            sl = lows[i-1] - (0.15 * c_atr)
            sl_dist = entry - sl
            if sl_dist <= 1.0 or sl_dist >= 40.0:
                continue
            tp = entry + (sl_dist * rr)

            outcome = -1
            for step in range(1, 25):
                fh = highs[i + step]
                fl = lows[i + step]
                if fl <= sl:
                    outcome = 0
                    break
                elif fh >= tp:
                    outcome = 1
                    break
            if outcome == -1:
                last_c = closes[i + 24]
                outcome = 1 if (last_c - entry) > 0 else 0

            trades_1h.append({"timestamp": times[i], "type": "LONG", "outcome": outcome})

        elif is_rgr_sell:
            entry = closes[i] - spread_cost
            sl = highs[i-1] + (0.15 * c_atr)
            sl_dist = sl - entry
            if sl_dist <= 1.0 or sl_dist >= 40.0:
                continue
            tp = entry - (sl_dist * rr)

            outcome = -1
            for step in range(1, 25):
                fh = highs[i + step]
                fl = lows[i + step]
                if fh >= sl:
                    outcome = 0
                    break
                elif fl <= tp:
                    outcome = 1
                    break
            if outcome == -1:
                last_c = closes[i + 24]
                outcome = 1 if (entry - last_c) > 0 else 0

            trades_1h.append({"timestamp": times[i], "type": "SHORT", "outcome": outcome})

    df_tr_1h = pd.DataFrame(trades_1h)
    df_tr_1h['month'] = df_tr_1h['timestamp'].dt.strftime('%B %Y')

    tot_1h = len(df_tr_1h)
    w_1h = (df_tr_1h['outcome'] == 1).sum()
    l_1h = tot_1h - w_1h
    wr_1h = (w_1h / tot_1h) * 100 if tot_1h > 0 else 0
    pf_1h = (w_1h * rr) / (l_1h * 1.0) if l_1h > 0 else 0

    print(f"Total 1H Trades in 2026 (Jan - Nov): {tot_1h}")
    print(f"Wins: {w_1h} | Losses: {l_1h} | Win Rate: {wr_1h:.1f}% | Profit Factor: {pf_1h:.2f}")

    print("\nMonth-by-Month Breakdown (1H 2026):")
    print(f"{'Month':<16} | {'Trades':>6} | {'Wins':>5} | {'Losses':>6} | {'Win Rate':>8} | {'Net R Return':>12}")
    print("-" * 65)
    for m, grp in df_tr_1h.groupby('month', sort=False):
        m_tot = len(grp)
        m_w = (grp['outcome'] == 1).sum()
        m_l = m_tot - m_w
        m_wr = (m_w / m_tot) * 100
        m_r = (m_w * 1.5) - (m_l * 1.0)
        print(f"{m:<16} | {m_tot:>6d} | {m_w:>5d} | {m_l:>6d} | {m_wr:>7.1f}% | {m_r:>+10.1f}R")

    # Capital sim for 1H
    bal = 100.0
    for _, tr in df_tr_1h.iterrows():
        bal += (5.0 * 1.5) if tr['outcome'] == 1 else -5.0
    print(f"\nFinal $100 Capital on 1H (Jan-Nov 2026 @ 5% Risk): ${bal:.2f} ({(bal-100):+.1f}%)")

if __name__ == "__main__":
    run_tests()
