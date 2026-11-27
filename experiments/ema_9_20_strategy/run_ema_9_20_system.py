import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

def run_ema_9_20_system():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_5y = os.path.join(base_dir, "data", "raw", "XAUUSD_5Y_5m.csv")
    raw_2026 = os.path.join(base_dir, "data", "raw_2026", "XAUUSD_2026_5m.csv")

    print("=================================================================")
    print("9 EMA & 20 EMA SYSTEM WITH MACHINE LEARNING FILTER (GOLD 5M)")
    print("=================================================================")

    # 1. Load Data
    t0 = time.time()
    print("Loading 5-Year Training Data and 2026 Test Data...")
    df_train = pd.read_csv(raw_5y)
    df_train['Datetime'] = pd.to_datetime(df_train['Datetime'])
    df_train = df_train.set_index('Datetime').sort_index()

    df_test = pd.read_csv(raw_2026)
    df_test['Datetime'] = pd.to_datetime(df_test['Datetime'])
    df_test = df_test.set_index('Datetime').sort_index()

    print(f"Loaded Train: {len(df_train):,} bars (2021-2025) | Test: {len(df_test):,} bars (2026) in {time.time()-t0:.1f}s")

    # 2. Feature Extraction Function for 9/20 EMA
    def process_ema_events(df, spread_cost=0.30, rr=1.5):
        c = df['close']
        h = df['high']
        l = df['low']
        o = df['open']
        v = df['volume']

        # Moving Averages
        ema9 = c.ewm(span=9, adjust=False).mean()
        ema20 = c.ewm(span=20, adjust=False).mean()
        ema200 = c.ewm(span=200, adjust=False).mean()

        # ATR 14
        prev_c = c.shift(1)
        tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr14 = tr.rolling(14, min_periods=1).mean()

        # Volume SMA
        vol_sma20 = v.rolling(20, min_periods=1).mean()

        # RSI 14
        delta = c.diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi14 = 100 - (100 / (1 + rs)).fillna(50)

        # ADX 14 (Trend strength)
        plus_dm = h.diff()
        minus_dm = l.diff()
        plus_dm = np.where((plus_dm > minus_dm) & (plus_dm > 0), plus_dm, 0.0)
        minus_dm = np.where((minus_dm > plus_dm) & (minus_dm > 0), minus_dm, 0.0)
        tr14_s = tr.rolling(14).sum().replace(0, np.nan)
        plus_di = 100 * (pd.Series(plus_dm, index=df.index).rolling(14).sum() / tr14_s)
        minus_di = 100 * (pd.Series(minus_dm, index=df.index).rolling(14).sum() / tr14_s)
        dx = 100 * (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)).fillna(0)
        adx14 = dx.rolling(14).mean().fillna(20)

        closes = c.values
        highs = h.values
        lows = l.values
        opens = o.values
        volumes = v.values
        timestamps = df.index

        ema9_v = ema9.values
        ema20_v = ema20.values
        ema200_v = ema200.values
        atr_v = atr14.values
        vol_sma_v = vol_sma20.values
        rsi_v = rsi14.values
        adx_v = adx14.values

        n = len(df)
        events = []
        last_trade_bar = -999

        for i in range(200, n - 24):
            # Enforce 30-min embargo gap
            if i < last_trade_bar + 6:
                continue

            c_close = closes[i]
            c_high = highs[i]
            c_low = lows[i]
            c_open = opens[i]
            c_atr = atr_v[i]
            if c_atr <= 0.05:
                continue

            # Check 9/20 EMA Crossover
            # Bullish Cross: ema9 crosses above ema20
            bull_cross = (ema9_v[i] > ema20_v[i]) and (ema9_v[i-1] <= ema20_v[i-1])
            # Bearish Cross: ema9 crosses below ema20
            bear_cross = (ema9_v[i] < ema20_v[i]) and (ema9_v[i-1] >= ema20_v[i-1])

            # Check 9/20 EMA Pullback / Bounce:
            # Bullish Pullback: ema9 > ema20, price dips into 9-20 pocket (low <= ema9) and closes above ema9
            bull_pullback = (ema9_v[i] > ema20_v[i]) and (c_low <= ema9_v[i]) and (c_close > ema9_v[i]) and (c_close > c_open)
            # Bearish Pullback: ema9 < ema20, price rallies into 9-20 pocket (high >= ema9) and closes below ema9
            bear_pullback = (ema9_v[i] < ema20_v[i]) and (c_high >= ema9_v[i]) and (c_close < ema9_v[i]) and (c_close < c_open)

            trade_type = None
            setup_name = None

            if bull_cross:
                trade_type = "LONG"
                setup_name = "CROSSOVER"
            elif bear_cross:
                trade_type = "SHORT"
                setup_name = "CROSSOVER"
            elif bull_pullback:
                trade_type = "LONG"
                setup_name = "PULLBACK"
            elif bear_pullback:
                trade_type = "SHORT"
                setup_name = "PULLBACK"

            if trade_type is None:
                continue

            # Features at the trigger bar
            ema_spread = abs(ema9_v[i] - ema20_v[i]) / c_atr
            ema9_slope = (ema9_v[i] - ema9_v[i-3]) / c_atr
            ema20_slope = (ema20_v[i] - ema20_v[i-5]) / c_atr
            above_200 = 1 if c_close > ema200_v[i] else -1
            rsi = rsi_v[i]
            adx = adx_v[i]
            vol_ratio = volumes[i] / max(vol_sma_v[i], 1.0)
            candle_body = abs(c_close - c_open) / max(c_high - c_low, 0.01)

            t = timestamps[i]
            hr = t.hour
            is_ny_session = 1 if (12 <= hr <= 17) else 0
            is_london_session = 1 if (7 <= hr <= 11) else 0

            # Execution parameters
            if trade_type == "LONG":
                entry = c_close + spread_cost  # Buy at ask
                # SL at recent swing low or below 20 EMA
                sl_ref = min(np.min(lows[i-3:i+1]), ema20_v[i] - 0.2*c_atr)
                sl = sl_ref - (0.2 * c_atr)
                sl_dist = entry - sl
                if sl_dist <= 0.40 or sl_dist >= 15.0:
                    continue
                tp = entry + (sl_dist * rr)

                # Simulate sequential outcome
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

                pnl = exit_price - entry

            else:
                entry = c_close - spread_cost  # Sell at bid
                sl_ref = max(np.max(highs[i-3:i+1]), ema20_v[i] + 0.2*c_atr)
                sl = sl_ref + (0.2 * c_atr)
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

                pnl = entry - exit_price

            events.append({
                "timestamp": t,
                "trade_type": trade_type,
                "setup_name": 1 if setup_name == "CROSSOVER" else 0,
                "entry": entry,
                "sl": sl,
                "tp": tp,
                "sl_dist": sl_dist,
                "pnl": pnl,
                "outcome": outcome,
                "r_pnl": rr if outcome == 1 else -1.0,
                # ML Features:
                "ema_spread": ema_spread,
                "ema9_slope": ema9_slope,
                "ema20_slope": ema20_slope,
                "above_200": above_200,
                "rsi": rsi,
                "adx": adx,
                "vol_ratio": vol_ratio,
                "candle_body": candle_body,
                "is_ny_session": is_ny_session,
                "is_london_session": is_london_session
            })
            last_trade_bar = i

        return pd.DataFrame(events)

    print("Extracting 9/20 EMA setups from 5-Year data...")
    df_events_train = process_ema_events(df_train, spread_cost=0.30, rr=1.5)
    print(f"5-Year Training Setups Extracted: {len(df_events_train):,}")

    print("Extracting 9/20 EMA setups from 2026 Test data...")
    df_events_test = process_ema_events(df_test, spread_cost=0.30, rr=1.5)
    print(f"2026 Out-Of-Sample Setups Extracted: {len(df_events_test):,}")

    feature_cols = [
        "setup_name",
        "ema_spread",
        "ema9_slope",
        "ema20_slope",
        "above_200",
        "rsi",
        "adx",
        "vol_ratio",
        "candle_body",
        "is_ny_session",
        "is_london_session"
    ]

    # Baseline 2026 Performance (NO ML FILTER - TRADING EVERY SIGNAL BLINDLY)
    print("\n=================================================================")
    print("STEP 1: RAW 9/20 EMA PERFORMANCE IN 2026 (NO MACHINE LEARNING)")
    print("=================================================================")
    
    tot_raw = len(df_events_test)
    wins_raw = (df_events_test['outcome'] == 1).sum()
    losses_raw = tot_raw - wins_raw
    wr_raw = (wins_raw / tot_raw) * 100
    gross_p_raw = wins_raw * 1.5
    gross_l_raw = losses_raw * 1.0
    pf_raw = gross_p_raw / gross_l_raw if gross_l_raw > 0 else 0

    print(f"Total Raw Trades: {tot_raw}")
    print(f"Wins: {wins_raw} | Losses: {losses_raw}")
    print(f"Raw Win Rate: {wr_raw:.1f}%")
    print(f"Raw Profit Factor: {pf_raw:.2f}")

    # Train HistGradientBoosting Model
    print("\n=================================================================")
    print("STEP 2: TRAINING MACHINE LEARNING TO CLASSIFY WORKING VS FAILING SETUPS")
    print("=================================================================")
    
    X_train = df_events_train[feature_cols].copy()
    y_train = df_events_train['outcome'].values

    X_test = df_events_test[feature_cols].copy()
    y_test = df_events_test['outcome'].values

    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.03,
        max_leaf_nodes=25,
        min_samples_leaf=40,
        random_state=42
    )
    model.fit(X_train, y_train)

    test_probs = model.predict_proba(X_test)[:, 1]
    df_events_test['pred_prob'] = test_probs

    auc = roc_auc_score(y_test, test_probs)
    print(f"Model Out-Of-Sample ROC-AUC Score: {auc:.4f}")

    print("\n=================================================================")
    print("STEP 3: NET PnL & METRICS ACROSS ML CONFIDENCE THRESHOLDS (NET OF ALL COSTS)")
    print("=================================================================")
    print(f"{'ML Filter':<20} | {'Trades':>6} | {'Win Rate':>8} | {'PF':>6} | {'$100 Start (2%)':>16} | {'$100 Start (5%)':>16} | {'$1000 Start ($20/tr)':>20}")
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
            # Risk-reward 1:1.5 with $0.30 spread already subtracted at entry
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

    # 1. No Filter (Raw)
    res_2_raw = sim_account(df_events_test, 100.0, 2.0)
    res_5_raw = sim_account(df_events_test, 100.0, 5.0)
    res_1k_raw = sim_account(df_events_test, 1000.0, 20.0)
    print(f"{'Raw (No ML Filter)':<20} | {tot_raw:>6d} | {wr_raw:>7.1f}% | {pf_raw:>6.2f} | {res_2_raw:>16} | {res_5_raw:>16} | {res_1k_raw:>20}")

    # 2. Percentile Filters
    for pct in [50, 30, 20, 10, 5]:
        cutoff = np.percentile(test_probs, 100 - pct)
        sub = df_events_test[df_events_test['pred_prob'] >= cutoff].copy()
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
        print(f"{label:<20} | {n:>6d} | {wr:>7.1f}% | {pf:>6.2f} | {res_2:>16} | {res_5:>16} | {res_1k:>20}")

    # Save to CSV
    out_csv = os.path.join(os.path.dirname(__file__), "ema_9_20_trades_2026.csv")
    df_events_test.to_csv(out_csv, index=False)
    print(f"\nSaved all 2026 trades with ML scores to: {out_csv}")

if __name__ == "__main__":
    run_ema_9_20_system()
