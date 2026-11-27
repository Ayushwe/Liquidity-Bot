import os
import pandas as pd
import numpy as np

base_dir = r"d:\liquidity-bot"
raw_5y = os.path.join(base_dir, "data", "raw", "XAUUSD_5Y_5m.csv")
raw_2026_5m = os.path.join(base_dir, "data", "raw_2026", "XAUUSD_2026_5m.csv")
raw_2026_1h = os.path.join(base_dir, "data", "raw_2026", "XAUUSD_2026_1h.csv")

def run_simulation(df, sl_buffer=2.0, tf_label="5M"):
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

    trades = []
    last_trade_bar = -999

    for i in range(100, len(df) - 25):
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
        tp = entry + (sl_dist * 2.0) if is_b else entry - (sl_dist * 2.0)

        outcome = -1
        for step in range(1, 25):
            fh, fl = h[i + step], l[i + step]
            if is_b:
                if fl <= sl:
                    outcome = 0
                    break
                elif fh >= tp:
                    outcome = 1
                    break
            else:
                if fh >= sl:
                    outcome = 0
                    break
                elif fl <= tp:
                    outcome = 1
                    break

        if outcome == -1:
            outcome = 1 if ((c[i+24] - entry) > 0 if is_b else (entry - c[i+24]) > 0) else 0

        last_trade_bar = i
        trades.append({
            'datetime': times[i],
            'year': times[i].year,
            'outcome': outcome,
            'r_pnl': 2.0 if outcome == 1 else -1.0,
            'sl_dist': sl_dist
        })

    return pd.DataFrame(trades)

print("Loading 5-Year Historical Data...")
df_5y = pd.read_csv(raw_5y)
df_5y['Datetime'] = pd.to_datetime(df_5y['Datetime'])
df_5y = df_5y.set_index('Datetime').sort_index()

res_5y = run_simulation(df_5y, sl_buffer=2.0, tf_label="5M")

print("\n" + "="*80)
print("PREVIOUS 5 YEARS (2021 - 2025) YEAR-BY-YEAR PERFORMANCE (5M XAUUSD)")
print("="*80)
print(f"{'Year':<8} | {'Trades':<8} | {'Wins':<6} | {'Losses':<7} | {'Win Rate':<10} | {'Profit Factor':<14} | {'Net Return (R)':<15} | {'Avg SL'}")
print("-"*80)

for yr, g in res_5y.groupby('year'):
    w = int((g['outcome'] == 1).sum())
    l_cnt = int((g['outcome'] == 0).sum())
    total = len(g)
    wr = (w / total * 100) if total > 0 else 0
    pf = (w * 2.0) / l_cnt if l_cnt > 0 else 0
    net_r = float(g['r_pnl'].sum())
    avg_sl = g['sl_dist'].mean()
    print(f"{yr:<8} | {total:<8} | {w:<6} | {l_cnt:<7} | {wr:6.2f}%    | {pf:6.2f}         | {net_r:+8.1f}R       | ${avg_sl:.2f}")

tot_w = int((res_5y['outcome'] == 1).sum())
tot_l = int((res_5y['outcome'] == 0).sum())
tot_trades = len(res_5y)
tot_wr = (tot_w / tot_trades * 100) if tot_trades > 0 else 0
tot_pf = (tot_w * 2.0) / tot_l if tot_l > 0 else 0
tot_net_r = float(res_5y['r_pnl'].sum())
print("-"*80)
print(f"{'TOTAL 5Y':<8} | {tot_trades:<8} | {tot_w:<6} | {tot_l:<7} | {tot_wr:6.2f}%    | {tot_pf:6.2f}         | {tot_net_r:+8.1f}R       | ${res_5y['sl_dist'].mean():.2f}")
print("="*80)

# Check 2026 data
print("\n" + "="*80)
print("CURRENT YEAR (2026) PERFORMANCE")
print("="*80)
df_2026_5m = pd.read_csv(raw_2026_5m)
df_2026_5m['Datetime'] = pd.to_datetime(df_2026_5m['Datetime'])
df_2026_5m = df_2026_5m.set_index('Datetime').sort_index()

res_2026 = run_simulation(df_2026_5m, sl_buffer=2.0, tf_label="5M")
w_26 = int((res_2026['outcome'] == 1).sum())
l_26 = int((res_2026['outcome'] == 0).sum())
tot_26 = len(res_2026)
wr_26 = (w_26 / tot_26 * 100)
pf_26 = (w_26 * 2.0) / l_26
net_r_26 = float(res_2026['r_pnl'].sum())
print(f"2026 (5M Intraday - Sep to Nov):")
print(f"  Trades: {tot_26} | Wins: {w_26} | Losses: {l_26} | WR: {wr_26:.2f}% | PF: {pf_26:.2f} | Net R: {net_r_26:+.1f}R | Avg SL: ${res_2026['sl_dist'].mean():.2f}")

# Also 1H for Jan to Nov 2026
df_2026_1h = pd.read_csv(raw_2026_1h)
df_2026_1h['Datetime'] = pd.to_datetime(df_2026_1h['Datetime'])
df_2026_1h = df_2026_1h.set_index('Datetime').sort_index()
res_2026_1h = run_simulation(df_2026_1h, sl_buffer=3.0, tf_label="1H")
w_1h = int((res_2026_1h['outcome'] == 1).sum())
l_1h = int((res_2026_1h['outcome'] == 0).sum())
tot_1h = len(res_2026_1h)
wr_1h = (w_1h / tot_1h * 100)
pf_1h = (w_1h * 2.0) / l_1h
net_r_1h = float(res_2026_1h['r_pnl'].sum())
print(f"\n2026 Full Year (1-Hour - Jan 02 to Nov 20):")
print(f"  Trades: {tot_1h} | Wins: {w_1h} | Losses: {l_1h} | WR: {wr_1h:.2f}% | PF: {pf_1h:.2f} | Net R: {net_r_1h:+.1f}R | Avg SL: ${res_2026_1h['sl_dist'].mean():.2f}")
