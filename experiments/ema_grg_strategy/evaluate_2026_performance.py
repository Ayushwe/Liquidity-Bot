import os
import pandas as pd
import numpy as np

def run():
    base_dir = r"d:\liquidity-bot"
    raw_2026_5m = os.path.join(base_dir, "data", "raw_2026", "XAUUSD_2026_5m.csv")
    df = pd.read_csv(raw_2026_5m)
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
        sl = (min(l[i], l[i-1], l[i-2]) - 2.0) if is_b else (max(h[i], h[i-1], h[i-2]) + 2.0)
        sl_dist = abs(entry - sl)
        if sl_dist <= 0.40 or sl_dist >= 15.0:
            continue
        tp = entry + (sl_dist * 2.0) if is_b else entry - (sl_dist * 2.0)

        outcome = -1
        exit_bar = i + 24
        for step in range(1, 25):
            fh, fl = h[i + step], l[i + step]
            if is_b:
                if fl <= sl:
                    outcome = 0
                    exit_bar = i + step
                    break
                elif fh >= tp:
                    outcome = 1
                    exit_bar = i + step
                    break
            else:
                if fh >= sl:
                    outcome = 0
                    exit_bar = i + step
                    break
                elif fl <= tp:
                    outcome = 1
                    exit_bar = i + step
                    break
        if outcome == -1:
            outcome = 1 if ((c[i+24] - entry) > 0 if is_b else (entry - c[i+24]) > 0) else 0

        last_trade_bar = i
        trades.append({
            'time': times[i],
            'month': times[i].strftime('%Y-%m'),
            'type': 'BUY' if is_b else 'SELL',
            'entry': entry,
            'sl': sl,
            'tp': tp,
            'sl_dist': sl_dist,
            'outcome': outcome,
            'r_pnl': 2.0 if outcome == 1 else -1.0
        })

    df_t = pd.DataFrame(trades)
    total_trades = len(df_t)
    wins = int((df_t['outcome'] == 1).sum())
    losses = int((df_t['outcome'] == 0).sum())
    wr = (wins / total_trades * 100) if total_trades > 0 else 0
    net_r = float(df_t['r_pnl'].sum())
    pf = (wins * 2.0) / losses if losses > 0 else 0

    print("==================================================")
    print("CURRENT YEAR (2026) PERFORMANCE SUMMARY (5M XAUUSD)")
    print("==================================================")
    print(f"Dataset Range: {times[0]} to {times[-1]}")
    print(f"Total Trades: {total_trades}")
    print(f"Wins: {wins} | Losses: {losses}")
    print(f"Win Rate: {wr:.2f}%")
    print(f"Risk-to-Reward: 1:2.0")
    print(f"Profit Factor: {pf:.2f}")
    print(f"Net R Return: {net_r:+.1f}R")
    print(f"Average Stop Loss: ${df_t['sl_dist'].mean():.2f}")
    print(f"Average Trades Per Day: ~{total_trades / 48:.1f} trades/day")

    print("\n---------------- MONTH-BY-MONTH BREAKDOWN ----------------")
    for m, g in df_t.groupby('month'):
        w_m = int((g['outcome'] == 1).sum())
        l_m = int((g['outcome'] == 0).sum())
        wr_m = (w_m / len(g) * 100) if len(g) > 0 else 0
        net_r_m = float(g['r_pnl'].sum())
        pf_m = (w_m * 2.0) / l_m if l_m > 0 else 999.0
        print(f"Month: {m} | Trades: {len(g):3d} | Wins: {w_m:2d} | Losses: {l_m:2d} | WR: {wr_m:5.1f}% | PF: {pf_m:4.2f} | Net R: {net_r_m:+5.1f}R")

    print("\n---------------- PORTFOLIO EQUITY SIMULATION ----------------")
    # 1. $100 starting account with $5 risk per trade (5% risk)
    eq_100 = [100.0]
    for r in df_t['r_pnl']:
        eq_100.append(eq_100[-1] + r * 5.0)
    peak_100 = np.maximum.accumulate(eq_100)
    dd_100 = np.array(eq_100) - peak_100
    max_dd_100 = abs(dd_100.min())

    print(f"Account 1: Starting Capital $100 (Risk: $5.00/trade = 5%)")
    print(f"  Ending Balance: ${eq_100[-1]:.2f}")
    print(f"  Net Profit: +${eq_100[-1] - 100:.2f} (+{(eq_100[-1] - 100):.1f}% ROI)")
    print(f"  Max Drawdown: -${max_dd_100:.2f}")

    # 2. $1,000 starting account with $20 risk per trade (2% risk)
    eq_1000 = [1000.0]
    for r in df_t['r_pnl']:
        eq_1000.append(eq_1000[-1] + r * 20.0)
    peak_1000 = np.maximum.accumulate(eq_1000)
    dd_1000 = np.array(eq_1000) - peak_1000
    max_dd_1000 = abs(dd_1000.min())

    print(f"\nAccount 2: Starting Capital $1,000 (Risk: $20.00/trade = 2%)")
    print(f"  Ending Balance: ${eq_1000[-1]:.2f}")
    print(f"  Net Profit: +${eq_1000[-1] - 1000:.2f} (+{(eq_1000[-1] - 1000)/10:.1f}% ROI)")
    print(f"  Max Drawdown: -${max_dd_1000:.2f}")

    # Longest win and loss streaks
    outcomes = df_t['outcome'].tolist()
    max_win_streak = 0
    max_loss_streak = 0
    cur_win = 0
    cur_loss = 0
    for out in outcomes:
        if out == 1:
            cur_win += 1
            cur_loss = 0
            if cur_win > max_win_streak:
                max_win_streak = cur_win
        else:
            cur_loss += 1
            cur_win = 0
            if cur_loss > max_loss_streak:
                max_loss_streak = cur_loss

    print(f"\nConsecutive Streaks:")
    print(f"  Max Winning Streak: {max_win_streak} wins")
    print(f"  Max Losing Streak: {max_loss_streak} losses")

if __name__ == "__main__":
    run()
