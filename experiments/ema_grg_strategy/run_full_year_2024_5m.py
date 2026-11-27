import os
import pandas as pd
import numpy as np

def run_full_year_2024_5m():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_5y_5m = os.path.join(base_dir, "data", "raw", "XAUUSD_5Y_5m.csv")

    print("Loading 2024 full 12-month 5M data...")
    df = pd.read_csv(raw_5y_5m)
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    df = df.set_index('Datetime').sort_index()

    # Filter full year 2024
    df_2024 = df.loc['2024-01-01':'2024-12-31'].copy()
    print(f"2024 5M Bars: {len(df_2024):,}")

    c = df_2024['close']
    h = df_2024['high']
    l = df_2024['low']
    o = df_2024['open']

    ema9 = c.ewm(span=9, adjust=False).mean().values
    ema20 = c.ewm(span=20, adjust=False).mean().values
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=1).mean().values

    closes = c.values
    highs = h.values
    lows = l.values
    opens = o.values
    times = df_2024.index
    n = len(df_2024)

    trades = []
    last_trade_bar = -999
    spread_cost = 0.30
    rr = 1.5

    for i in range(100, n - 25):
        if i < last_trade_bar + 6:
            continue

        c_atr = atr[i]
        if c_atr <= 0.05:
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
            if sl_dist <= 0.40 or sl_dist >= 15.0:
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

            trades.append({"timestamp": times[i], "type": "LONG", "outcome": outcome})
            last_trade_bar = i

        elif is_rgr_sell:
            entry = closes[i] - spread_cost
            sl = highs[i-1] + (0.15 * c_atr)
            sl_dist = sl - entry
            if sl_dist <= 0.40 or sl_dist >= 15.0:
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

            trades.append({"timestamp": times[i], "type": "SHORT", "outcome": outcome})
            last_trade_bar = i

    df_tr = pd.DataFrame(trades)
    df_tr['month'] = df_tr['timestamp'].dt.strftime('%B %Y')
    tot = len(df_tr)
    w = (df_tr['outcome'] == 1).sum()
    l = tot - w
    wr = (w / tot) * 100
    pf = (w * rr) / (l * 1.0)
    print(f"\n========================================================")
    print(f"FULL YEAR 2024 (12 MONTHS) 5M TIMEFRAME RESULTS")
    print(f"========================================================")
    print(f"Total Trades: {tot} | Wins: {w} | Losses: {l} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f}")

    print("\nMonth-by-Month Breakdown (Full 12 Months 2024 on 5M):")
    for m, grp in df_tr.groupby('month', sort=False):
        m_tot = len(grp)
        m_w = (grp['outcome'] == 1).sum()
        m_l = m_tot - m_w
        m_wr = (m_w / m_tot) * 100
        m_r = (m_w * 1.5) - (m_l * 1.0)
        print(f"  {m:<16} | Trades: {m_tot:3d} | Wins: {m_w:2d} | Losses: {m_l:2d} | Win Rate: {m_wr:5.1f}% | Net R: {m_r:+5.1f}R")

if __name__ == "__main__":
    run_full_year_2024_5m()
