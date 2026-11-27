import os
import pandas as pd
import numpy as np

base_dir = r"d:\liquidity-bot"
raw_2026_1h = os.path.join(base_dir, "data", "raw_2026", "XAUUSD_2026_1h.csv")
df = pd.read_csv(raw_2026_1h)
df['Datetime'] = pd.to_datetime(df['Datetime'])
df = df.set_index('Datetime').sort_index()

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

for i in range(50, len(df) - 25):
    if i < last_trade_bar + 2:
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
    # For 1H, buffer of 2.0 or 3.0 pts
    sl = (min(l[i], l[i-1], l[i-2]) - 2.0) if is_b else (max(h[i], h[i-1], h[i-2]) + 2.0)
    sl_dist = abs(entry - sl)
    if sl_dist <= 1.0 or sl_dist >= 40.0:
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
        'time': times[i],
        'month': times[i].strftime('%Y-%m'),
        'outcome': outcome,
        'r_pnl': 2.0 if outcome == 1 else -1.0,
        'sl_dist': sl_dist
    })

df_t = pd.DataFrame(trades)
print("==================================================================")
print("2026 FULL YEAR (JANUARY 2026 - NOVEMBER 2026) 1-HOUR PERFORMANCE")
print("==================================================================")
print(f"{'Month':<10} | {'Trades':<8} | {'Wins':<6} | {'Losses':<7} | {'Win Rate':<10} | {'PF':<8} | {'Net Return (R)'}")
print("-" * 75)
for m, g in df_t.groupby('month'):
    w = int((g['outcome'] == 1).sum())
    l_cnt = int((g['outcome'] == 0).sum())
    wr = (w / len(g) * 100) if len(g) > 0 else 0
    pf = (w * 2.0) / l_cnt if l_cnt > 0 else 999.0
    net_r = float(g['r_pnl'].sum())
    print(f"{m:<10} | {len(g):<8} | {w:<6} | {l_cnt:<7} | {wr:6.2f}%    | {pf:6.2f}   | {net_r:+6.1f}R")

tot_w = int((df_t['outcome'] == 1).sum())
tot_l = int((df_t['outcome'] == 0).sum())
tot_trades = len(df_t)
tot_wr = (tot_w / tot_trades * 100) if tot_trades > 0 else 0
tot_pf = (tot_w * 2.0) / tot_l if tot_l > 0 else 0
tot_net_r = float(df_t['r_pnl'].sum())
print("-" * 75)
print(f"{'FULL 2026':<10} | {tot_trades:<8} | {tot_w:<6} | {tot_l:<7} | {tot_wr:6.2f}%    | {tot_pf:6.2f}   | {tot_net_r:+6.1f}R")
print(f"Average SL: ${df_t['sl_dist'].mean():.2f}")
