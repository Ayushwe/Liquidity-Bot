import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

def run_grg_rgr_ema_system():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_5y = os.path.join(base_dir, "data", "raw", "XAUUSD_5Y_5m.csv")
    raw_2026 = os.path.join(base_dir, "data", "raw_2026", "XAUUSD_2026_5m.csv")

    print("=================================================================")
    print("9/20 EMA RETEST + GRG / RGR BREAKOUT SYSTEM (5-YEAR ML BACKTEST)")
    print("=================================================================")

    # 1. Load Data
    t0 = time.time()
    df_train = pd.read_csv(raw_5y)
    df_train['Datetime'] = pd.to_datetime(df_train['Datetime'])
    df_train = df_train.set_index('Datetime').sort_index()

    df_test = pd.read_csv(raw_2026)
    df_test['Datetime'] = pd.to_datetime(df_test['Datetime'])
    df_test = df_test.set_index('Datetime').sort_index()
    print(f"Loaded Train: {len(df_train):,} bars | Test: {len(df_test):,} bars in {time.time()-t0:.1f}s")

    def extract_grg_rgr_events(df, spread_cost=0.30, rr=1.5):
        c = df['close']
        h = df['high']
        l = df['low']
        o = df['open']
        v = df['volume']

        ema9 = c.ewm(span=9, adjust=False).mean().values
        ema20 = c.ewm(span=20, adjust=False).mean().values
        ema200 = c.ewm(span=200, adjust=False).mean().values

        prev_c = c.shift(1)
        tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14, min_periods=1).mean().values
        vol_sma = v.rolling(20, min_periods=1).mean().values

        closes = c.values
        highs = h.values
        lows = l.values
        opens = o.values
        volumes = v.values
        times = df.index
        n = len(df)

        events = []
        last_trade_bar = -999

        for i in range(100, n - 25):
            # Enforce 30-min minimum gap between trades
            if i < last_trade_bar + 6:
                continue

            c_atr = atr[i]
            if c_atr <= 0.05:
                continue

            # Check BUY: GRG (Green - Red - Green) Pattern on EMA Retest
            # Conditions:
            # 1. 9 EMA > 20 EMA (Uptrend)
            # 2. Bar i-2: Green candle (closes[i-2] > opens[i-2])
            # 3. Bar i-1: Red pullback candle (closes[i-1] < opens[i-1]) dipping to/near 9 EMA (lows[i-1] <= ema9[i-1] + 0.15*c_atr)
            # 4. Bar i: Green breakout candle (closes[i] > opens[i]) that closes ABOVE high of Bar i-1 (closes[i] > highs[i-1])
            is_grg_buy = (
                (ema9[i] > ema20[i]) and
                (closes[i-2] > opens[i-2]) and
                (closes[i-1] < opens[i-1]) and
                (lows[i-1] <= ema9[i-1] + 0.20 * c_atr) and
                (closes[i] > opens[i]) and
                (closes[i] > highs[i-1])
            )

            # Check SELL: RGR (Red - Green - Red) Pattern on EMA Retest
            # Conditions:
            # 1. 9 EMA < 20 EMA (Downtrend)
            # 2. Bar i-2: Red candle (closes[i-2] < opens[i-2])
            # 3. Bar i-1: Green pullback candle (closes[i-1] > opens[i-1]) rallying to/near 9 EMA (highs[i-1] >= ema9[i-1] - 0.20*c_atr)
            # 4. Bar i: Red breakdown candle (closes[i] < opens[i]) that closes BELOW low of Bar i-1 (closes[i] < lows[i-1])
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

            # Features
            ema_spread = abs(ema9[i] - ema20[i]) / c_atr
            ema9_slope = (ema9[i] - ema9[i-3]) / c_atr
            above_200 = 1 if closes[i] > ema200[i] else -1
            body_size = abs(closes[i] - opens[i]) / max(highs[i] - lows[i], 0.01)
            vol_expansion = volumes[i] / max(volumes[i-1], 1.0)
            vol_vs_sma = volumes[i] / max(vol_sma[i], 1.0)
            
            t = times[i]
            hr = t.hour
            is_ny = 1 if (12 <= hr <= 17) else 0
            is_london = 1 if (7 <= hr <= 11) else 0

            # Execution
            if trade_type == "LONG":
                entry = closes[i] + spread_cost
                # SL right below the Red pullback candle (Bar i-1)
                sl = lows[i-1] - (0.15 * c_atr)
                sl_dist = entry - sl
                if sl_dist <= 0.40 or sl_dist >= 15.0:
                    continue
                tp = entry + (sl_dist * rr)

                outcome = -1
                exit_price = entry
                for step in range(1, 25):
                    fh = highs[i + step]
                    fl = lows[i + step]
                    if fl <= sl:
                        outcome = 0
                        exit_price = sl
                        break
                    elif fh >= tp:
                        outcome = 1
                        exit_price = tp
                        break
                if outcome == -1:
                    last_c = closes[i + 24]
                    outcome = 1 if (last_c - entry) > 0 else 0
                    exit_price = last_c

            else:
                entry = closes[i] - spread_cost
                # SL right above the Green pullback candle (Bar i-1)
                sl = highs[i-1] + (0.15 * c_atr)
                sl_dist = sl - entry
                if sl_dist <= 0.40 or sl_dist >= 15.0:
                    continue
                tp = entry - (sl_dist * rr)

                outcome = -1
                exit_price = entry
                for step in range(1, 25):
                    fh = highs[i + step]
                    fl = lows[i + step]
                    if fh >= sl:
                        outcome = 0
                        exit_price = sl
                        break
                    elif fl <= tp:
                        outcome = 1
                        exit_price = tp
                        break
                if outcome == -1:
                    last_c = closes[i + 24]
                    outcome = 1 if (entry - last_c) > 0 else 0
                    exit_price = last_c

            events.append({
                "timestamp": t,
                "trade_type": trade_type,
                "entry": entry,
                "sl": sl,
                "tp": tp,
                "sl_dist": sl_dist,
                "outcome": outcome,
                "r_pnl": rr if outcome == 1 else -1.0,
                # ML features:
                "ema_spread": ema_spread,
                "ema9_slope": ema9_slope,
                "above_200": above_200,
                "body_size": body_size,
                "vol_expansion": vol_expansion,
                "vol_vs_sma": vol_vs_sma,
                "is_ny": is_ny,
                "is_london": is_london
            })
            last_trade_bar = i

        return pd.DataFrame(events)

    print("Extracting GRG / RGR events from 5-Year Training Data...")
    df_train_events = extract_grg_rgr_events(df_train, spread_cost=0.30, rr=1.5)
    print(f"5-Year GRG/RGR Setups Extracted: {len(df_train_events):,}")

    print("Extracting GRG / RGR events from 2026 Test Data...")
    df_test_events = extract_grg_rgr_events(df_test, spread_cost=0.30, rr=1.5)
    print(f"2026 Out-Of-Sample Setups Extracted: {len(df_test_events):,}")

    # 1. Raw Performance (No ML)
    tot_raw = len(df_test_events)
    wins_raw = (df_test_events['outcome'] == 1).sum()
    losses_raw = tot_raw - wins_raw
    wr_raw = (wins_raw / tot_raw) * 100
    pf_raw = (wins_raw * 1.5) / (losses_raw * 1.0) if losses_raw > 0 else 0

    print("\n=================================================================")
    print("STEP 1: RAW GRG / RGR RETEST PERFORMANCE IN 2026 (NO MACHINE LEARNING)")
    print("=================================================================")
    print(f"Total Trades: {tot_raw} ({tot_raw/48:.1f} / day)")
    print(f"Wins: {wins_raw} | Losses: {losses_raw}")
    print(f"Win Rate (at 1:1.5 R:R): {wr_raw:.1f}%")
    print(f"Profit Factor: {pf_raw:.2f}")

    # 2. Train Machine Learning Model
    print("\n=================================================================")
    print("STEP 2: TRAINING MACHINE LEARNING MODEL TO FILTER WORKING SETUPS")
    print("=================================================================")
    
    feature_cols = [
        "ema_spread",
        "ema9_slope",
        "above_200",
        "body_size",
        "vol_expansion",
        "vol_vs_sma",
        "is_ny",
        "is_london"
    ]

    X_train = df_train_events[feature_cols].copy()
    y_train = df_train_events['outcome'].values

    X_test = df_test_events[feature_cols].copy()
    y_test = df_test_events['outcome'].values

    model = HistGradientBoostingClassifier(
        max_iter=180,
        learning_rate=0.03,
        max_leaf_nodes=20,
        min_samples_leaf=35,
        random_state=42
    )
    model.fit(X_train, y_train)

    test_probs = model.predict_proba(X_test)[:, 1]
    df_test_events['pred_prob'] = test_probs

    auc = roc_auc_score(y_test, test_probs)
    print(f"2026 Out-Of-Sample ROC-AUC Score: {auc:.4f}")

    # 3. Capital Simulation
    print("\n=================================================================")
    print("STEP 3: NET PnL & CAPITAL SURVIVAL SIMULATION (NET OF ALL COSTS)")
    print("=================================================================")
    print(f"{'Filter Tier':<22} | {'Trades':>6} | {'Win Rate':>8} | {'PF':>6} | {'$100 Start (2%)':>16} | {'$100 Start (5%)':>16} | {'$1000 Start ($20/tr)':>20}")
    print("-" * 105)

    def sim_account(sub_df, start_bal, risk_amt):
        bal = float(start_bal)
        peak = float(start_bal)
        max_dd = 0.0
        blown = False
        for _, r in sub_df.iterrows():
            if bal <= risk_amt:
                blown = True
                break
            trade_pnl = (risk_amt * 1.5) if r['outcome'] == 1 else -risk_amt
            bal += trade_pnl
            if bal > peak:
                peak = bal
            dd = peak - bal
            if dd > max_dd:
                max_dd = dd
        if blown:
            return "BLOWN ❌"
        net_ret = bal - start_bal
        return f"${bal:.2f} ({net_ret:+.1f})"

    res_2_raw = sim_account(df_test_events, 100.0, 2.0)
    res_5_raw = sim_account(df_test_events, 100.0, 5.0)
    res_1k_raw = sim_account(df_test_events, 1000.0, 20.0)
    print(f"{'Raw (No ML Filter)':<22} | {tot_raw:>6d} | {wr_raw:>7.1f}% | {pf_raw:>6.2f} | {res_2_raw:>16} | {res_5_raw:>16} | {res_1k_raw:>20}")

    for pct in [50, 30, 20, 10, 5]:
        cutoff = np.percentile(test_probs, 100 - pct)
        sub = df_test_events[df_test_events['pred_prob'] >= cutoff].copy()
        n = len(sub)
        if n == 0:
            continue
        w = (sub['outcome'] == 1).sum()
        l = n - w
        wr = (w / n) * 100
        pf = (w * 1.5) / (l * 1.0) if l > 0 else 0

        res_2 = sim_account(sub, 100.0, 2.0)
        res_5 = sim_account(sub, 100.0, 5.0)
        res_1k = sim_account(sub, 1000.0, 20.0)

        label = f"Top {pct}% (P>={cutoff:.3f})"
        print(f"{label:<22} | {n:>6d} | {wr:>7.1f}% | {pf:>6.2f} | {res_2:>16} | {res_5:>16} | {res_1k:>20}")

    out_csv = os.path.join(os.path.dirname(__file__), "grg_rgr_trades_2026.csv")
    df_test_events.to_csv(out_csv, index=False)
    print(f"\nSaved trade log to: {out_csv}")

if __name__ == "__main__":
    run_grg_rgr_ema_system()
