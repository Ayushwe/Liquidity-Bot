import os
import pandas as pd
import numpy as np

base_dir = r"d:\liquidity-bot"
raw_5y = os.path.join(base_dir, "data", "raw", "XAUUSD_5Y_5m.csv")
raw_2026 = os.path.join(base_dir, "data", "raw_2026", "XAUUSD_2026_5m.csv")

def evaluate_data(file_path, label):
    df = pd.read_csv(file_path)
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

    print(f"\n================ {label} ================")
    for mode in ['script_baseline', 'user_exact']:
        trades = []
        last_trade_bar = -999
        for i in range(100, len(df) - 25):
            if i < last_trade_bar + 3:
                continue
            c_atr = atr[i]
            if c_atr <= 0.05:
                continue

            if mode == 'script_baseline':
                # Entry: close > candle 2 high
                # SL: candle 2 low - 0.15*ATR
                is_buy = (
                    (ema9[i] > ema20[i]) and
                    (c[i-2] > o[i-2]) and
                    (c[i-1] < o[i-1]) and
                    (l[i-1] <= ema9[i-1] + 0.20 * c_atr) and
                    (c[i] > o[i]) and
                    (c[i] > h[i-1])
                )
                is_sell = (
                    (ema9[i] < ema20[i]) and
                    (c[i-2] < o[i-2]) and
                    (c[i-1] > o[i-1]) and
                    (h[i-1] >= ema9[i-1] - 0.20 * c_atr) and
                    (c[i] < o[i]) and
                    (c[i] < l[i-1])
                )
            else:
                # User's exact rule:
                # Entry: close > BOTH candle 1 and candle 2 high
                # SL: lowest low of 3 candles - 2.0 pts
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
            if mode == 'script_baseline':
                sl = (l[i-1] - 0.15 * c_atr) if is_b else (h[i-1] + 0.15 * c_atr)
            else:
                sl = (min(l[i], l[i-1], l[i-2]) - 2.0) if is_b else (max(h[i], h[i-1], h[i-2]) + 2.0)

            sl_dist = abs(entry - sl)
            if sl_dist <= 0.40 or sl_dist >= 15.0:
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
            trades.append({'outcome': outcome, 'sl_dist': sl_dist})

        df_t = pd.DataFrame(trades)
        w = int((df_t['outcome'] == 1).sum())
        l_cnt = int((df_t['outcome'] == 0).sum())
        total = len(df_t)
        wr = (w / total * 100) if total > 0 else 0
        pf = (w * 2.0) / l_cnt if l_cnt > 0 else 0
        net_r = (w * 2.0) - l_cnt
        avg_sl = df_t['sl_dist'].mean() if total > 0 else 0

        print(f"[{mode.upper()}] Total: {total} | Wins: {w} | Losses: {l_cnt} | WR: {wr:.2f}% | PF: {pf:.2f} | Net R: {net_r:+.1f}R | Avg SL: ${avg_sl:.2f}")

if __name__ == "__main__":
    evaluate_data(raw_2026, "2026 Test Data (Sep - Nov 2026)")
    evaluate_data(raw_5y, "5-Year Historical Data (2021 - 2025)")
