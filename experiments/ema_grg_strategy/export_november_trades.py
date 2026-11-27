import os
import pandas as pd
import numpy as np

def export_nov_trades():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_2026_5m = os.path.join(base_dir, "data", "raw_2026", "XAUUSD_2026_5m.csv")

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
    rr = 2.0

    trades = []
    last_trade_bar = -999

    for i in range(100, n - 25):
        if i < last_trade_bar + 3:
            continue

        c_atr = atr[i]
        if c_atr <= 0.05:
            continue

        t = times[i]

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

        if not (is_grg_buy or is_rgr_sell):
            continue

        trade_type = "BUY" if is_grg_buy else "SELL"

        if trade_type == "BUY":
            entry = closes[i] + spread_cost
            sl = lows[i-1] - (0.15 * c_atr)
            sl_dist = entry - sl
            if sl_dist <= 0.40 or sl_dist >= 15.0:
                continue
            tp = entry + (sl_dist * rr)

            outcome = -1
            exit_time = times[i + 24]
            exit_price = closes[i + 24]
            for step in range(1, 25):
                fh = highs[i + step]
                fl = lows[i + step]
                if fl <= sl:
                    outcome = 0
                    exit_time = times[i + step]
                    exit_price = sl
                    break
                elif fh >= tp:
                    outcome = 1
                    exit_time = times[i + step]
                    exit_price = tp
                    break
            if outcome == -1:
                outcome = 1 if (exit_price - entry) > 0 else 0

        else:
            entry = closes[i] - spread_cost
            sl = highs[i-1] + (0.15 * c_atr)
            sl_dist = sl - entry
            if sl_dist <= 0.40 or sl_dist >= 15.0:
                continue
            tp = entry - (sl_dist * rr)

            outcome = -1
            exit_time = times[i + 24]
            exit_price = closes[i + 24]
            for step in range(1, 25):
                fh = highs[i + step]
                fl = lows[i + step]
                if fh >= sl:
                    outcome = 0
                    exit_time = times[i + step]
                    exit_price = sl
                    break
                elif fl <= tp:
                    outcome = 1
                    exit_time = times[i + step]
                    exit_price = tp
                    break
            if outcome == -1:
                outcome = 1 if (entry - exit_price) > 0 else 0

        trades.append({
            "trade_no": len(trades) + 1,
            "timestamp": t,
            "type": trade_type,
            "entry_price": round(entry, 2),
            "stop_loss": round(sl, 2),
            "take_profit": round(tp, 2),
            "sl_points": round(sl_dist, 2),
            "tp_points": round(sl_dist * rr, 2),
            "outcome": "WIN" if outcome == 1 else "LOSS",
            "exit_time": exit_time,
            "exit_price": round(exit_price, 2)
        })
        last_trade_bar = i

    df_all = pd.DataFrame(trades)
    df_all['timestamp'] = pd.to_datetime(df_all['timestamp'])
    
    # Filter November 2026
    df_nov = df_all[(df_all['timestamp'] >= '2026-11-01') & (df_all['timestamp'] <= '2026-11-30')].copy()
    df_nov['nov_trade_no'] = range(1, len(df_nov) + 1)

    # Save to reports directory
    reports_dir = os.path.join(base_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    out_csv = os.path.join(reports_dir, "november_2026_grg_trades.csv")
    df_nov.to_csv(out_csv, index=False)

    print(f"Total November 2026 Trades: {len(df_nov)}")
    wins = (df_nov['outcome'] == "WIN").sum()
    losses = len(df_nov) - wins
    print(f"Wins: {wins} | Losses: {losses} | Win Rate: {(wins/len(df_nov))*100:.1f}%")
    print(f"Saved complete CSV to: {out_csv}")

    # Output formatted markdown rows
    print("\nFormatted Table Preview:")
    for _, r in df_nov.iterrows():
        res_emoji = "✅ WIN" if r['outcome'] == "WIN" else "❌ LOSS"
        print(f"#{r['nov_trade_no']:02d} | {str(r['timestamp']):<16} | {r['type']:<4} | Entry: {r['entry_price']:>7.2f} | SL: {r['stop_loss']:>7.2f} | TP: {r['take_profit']:>7.2f} | Risk: {r['sl_points']:>4.2f} pt | {res_emoji}")

if __name__ == "__main__":
    export_nov_trades()
