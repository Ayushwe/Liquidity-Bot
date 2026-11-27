import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score

def run_dual_model_ensemble():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_5y = os.path.join(base_dir, "data", "raw", "XAUUSD_5Y_5m.csv")
    raw_2026 = os.path.join(base_dir, "data", "raw_2026", "XAUUSD_2026_5m.csv")

    print("=================================================================")
    print("DUAL-MODEL ENSEMBLE: WINNER SPECIALIST + TRAP/FAILURE SPECIALIST")
    print("=================================================================")
    print("Training on 5-Year Data (2021-2025) strictly. Testing on 2026 Data.")

    # 1. Load Data
    t0 = time.time()
    df_train = pd.read_csv(raw_5y)
    df_train['Datetime'] = pd.to_datetime(df_train['Datetime'])
    df_train = df_train.set_index('Datetime').sort_index()

    df_test = pd.read_csv(raw_2026)
    df_test['Datetime'] = pd.to_datetime(df_test['Datetime'])
    df_test = df_test.set_index('Datetime').sort_index()
    print(f"Loaded 5Y Train: {len(df_train):,} bars | 2026 Test: {len(df_test):,} bars in {time.time()-t0:.1f}s")

    # 2. Extract GRG / RGR Setups at 1:2 R:R with rich features
    def extract_setups(df, spread_cost=0.30, rr=2.0):
        c = df['close']
        h = df['high']
        l = df['low']
        o = df['open']
        v = df['volume']

        ema9 = c.ewm(span=9, adjust=False).mean().values
        ema20 = c.ewm(span=20, adjust=False).mean().values
        ema50 = c.ewm(span=50, adjust=False).mean().values
        ema200 = c.ewm(span=200, adjust=False).mean().values

        prev_c = c.shift(1)
        tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr14 = tr.rolling(14, min_periods=1).mean().values
        atr50 = tr.rolling(50, min_periods=1).mean().values
        vol_sma20 = v.rolling(20, min_periods=1).mean().values

        # RSI 14
        delta = c.diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi14 = (100 - (100 / (1 + rs)).fillna(50)).values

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
            if i < last_trade_bar + 3:
                continue

            c_atr = atr14[i]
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

            if not (is_grg_buy or is_rgr_sell):
                continue

            trade_type = "LONG" if is_grg_buy else "SHORT"

            # Features:
            ema_spread = abs(ema9[i] - ema20[i]) / c_atr
            ema9_slope = (ema9[i] - ema9[i-3]) / c_atr
            ema20_slope = (ema20[i] - ema20[i-5]) / c_atr
            above_200 = 1 if closes[i] > ema200[i] else -1
            above_50 = 1 if closes[i] > ema50[i] else -1
            vol_compression = c_atr / max(atr50[i], 0.01)
            rsi = rsi14[i]
            candle_body = abs(closes[i] - opens[i]) / max(highs[i] - lows[i], 0.01)
            pullback_depth = abs(lows[i-1] - ema9[i-1]) / c_atr if is_grg_buy else abs(highs[i-1] - ema9[i-1]) / c_atr
            vol_expansion = volumes[i] / max(volumes[i-1], 1.0)
            vol_ratio_sma = volumes[i] / max(vol_sma20[i], 1.0)

            t = times[i]
            hr = t.hour
            is_ny = 1 if (12 <= hr <= 17) else 0
            is_london = 1 if (7 <= hr <= 11) else 0

            # Execution
            if trade_type == "LONG":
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

            else:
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

            events.append({
                "timestamp": t,
                "trade_type": trade_type,
                "entry": entry,
                "sl": sl,
                "tp": tp,
                "sl_dist": sl_dist,
                "outcome": outcome,        # 1 = Win, 0 = Loss
                "is_trap": 1 if outcome == 0 else 0,  # 1 = Trap/Loss, 0 = Clean win
                # ML Feature Set:
                "ema_spread": ema_spread,
                "ema9_slope": ema9_slope,
                "ema20_slope": ema20_slope,
                "above_200": above_200,
                "above_50": above_50,
                "vol_compression": vol_compression,
                "rsi": rsi,
                "candle_body": candle_body,
                "pullback_depth": pullback_depth,
                "vol_expansion": vol_expansion,
                "vol_ratio_sma": vol_ratio_sma,
                "is_ny": is_ny,
                "is_london": is_london
            })
            last_trade_bar = i

        return pd.DataFrame(events)

    print("Extracting 5-Year training setups...")
    df_train_events = extract_setups(df_train, spread_cost=0.30, rr=2.0)
    print(f"5-Year Setups: {len(df_train_events):,} (Wins: {(df_train_events['outcome']==1).sum():,}, Losses: {(df_train_events['outcome']==0).sum():,})")

    print("Extracting 2026 out-of-sample test setups...")
    df_test_events = extract_setups(df_test, spread_cost=0.30, rr=2.0)
    print(f"2026 Test Setups: {len(df_test_events):,}")

    feature_cols = [
        "ema_spread",
        "ema9_slope",
        "ema20_slope",
        "above_200",
        "above_50",
        "vol_compression",
        "rsi",
        "candle_body",
        "pullback_depth",
        "vol_expansion",
        "vol_ratio_sma",
        "is_ny",
        "is_london"
    ]

    X_train = df_train_events[feature_cols].copy()
    y_win_train = df_train_events['outcome'].values
    y_trap_train = df_train_events['is_trap'].values

    X_test = df_test_events[feature_cols].copy()
    y_test = df_test_events['outcome'].values

    # -------------------------------------------------------------
    # MODEL 1: THE WINNER SPECIALIST (Trained to detect Winners)
    # -------------------------------------------------------------
    print("\nTraining Model 1 (The Winner Specialist)...")
    # We give higher weight to winners so it specializes in true expansion signals
    weights_win = np.where(y_win_train == 1, 2.0, 1.0)
    model_winner = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.03,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        random_state=42
    )
    model_winner.fit(X_train, y_win_train, sample_weight=weights_win)
    prob_win = model_winner.predict_proba(X_test)[:, 1]
    df_test_events['prob_win'] = prob_win

    # -------------------------------------------------------------
    # MODEL 2: THE TRAP / FAILURE SPECIALIST (Trained to detect Losses & Traps)
    # -------------------------------------------------------------
    print("Training Model 2 (The Trap / Failure Specialist)...")
    # We give higher weight to traps so it specializes in vetoing bad signals
    weights_trap = np.where(y_trap_train == 1, 2.0, 1.0)
    model_trap = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.03,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        random_state=100
    )
    model_trap.fit(X_train, y_trap_train, sample_weight=weights_trap)
    prob_trap = model_trap.predict_proba(X_test)[:, 1]
    df_test_events['prob_trap'] = prob_trap

    print("\n=================================================================")
    print("DUAL-MODEL CONSENSUS EVALUATION ON 2026 OUT-OF-SAMPLE DATA (1:2 R:R)")
    print("=================================================================")
    print("Rule: Trade executes ONLY when Winner Model APPROVES and Trap Model DOES NOT VETO!")
    print(f"{'Consensus Gate':<30} | {'Trades':>6} | {'Win Rate':>8} | {'PF':>6} | {'$100 Start (5%)':>16} | {'$1000 Start ($20/tr)':>20}")
    print("-" * 95)

    def sim_pnl(sub_df, start_bal, risk_amt):
        bal = float(start_bal)
        peak = float(start_bal)
        for _, r in sub_df.iterrows():
            if bal <= risk_amt:
                return "BLOWN ❌"
            pnl = (risk_amt * 2.0) if r['outcome'] == 1 else -risk_amt
            bal += pnl
            if bal > peak:
                peak = bal
        ret = bal - start_bal
        return f"${bal:.2f} ({ret:+.1f}$)"

    # Baseline (Raw - No Model)
    tot_raw = len(df_test_events)
    w_raw = (df_test_events['outcome'] == 1).sum()
    l_raw = tot_raw - w_raw
    wr_raw = (w_raw / tot_raw) * 100
    pf_raw = (w_raw * 2.0) / (l_raw * 1.0)
    pnl_100_raw = sim_pnl(df_test_events, 100.0, 5.0)
    pnl_1k_raw = sim_pnl(df_test_events, 1000.0, 20.0)
    print(f"{'Raw (No Models)':<30} | {tot_raw:>6d} | {wr_raw:>7.1f}% | {pf_raw:>6.2f} | {pnl_100_raw:>16} | {pnl_1k_raw:>20}")

    print(f"Prob Win: min={prob_win.min():.3f}, median={np.median(prob_win):.3f}, max={prob_win.max():.3f}")
    print(f"Prob Trap: min={prob_trap.min():.3f}, median={np.median(prob_trap):.3f}, max={prob_trap.max():.3f}")

    # Run evaluation for rr=1.0 and rr=2.0
    for test_rr in [1.0, 1.2, 2.0]:
        print(f"\n========================================================")
        print(f"DUAL-MODEL CONSENSUS AT RISK-TO-REWARD 1:{test_rr:.1f}")
        print(f"========================================================")
        df_tr_rr = extract_setups(df_train, spread_cost=0.30, rr=test_rr)
        df_te_rr = extract_setups(df_test, spread_cost=0.30, rr=test_rr)

        X_tr = df_tr_rr[feature_cols].copy()
        y_w_tr = df_tr_rr['outcome'].values
        y_t_tr = df_tr_rr['is_trap'].values
        X_te = df_te_rr[feature_cols].copy()
        y_te = df_te_rr['outcome'].values

        m_win = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.03, max_leaf_nodes=25, min_samples_leaf=40, random_state=42)
        m_win.fit(X_tr, y_w_tr)
        p_w = m_win.predict_proba(X_te)[:, 1]

        m_tr = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.03, max_leaf_nodes=25, min_samples_leaf=40, random_state=100)
        m_tr.fit(X_tr, y_t_tr)
        p_t = m_tr.predict_proba(X_te)[:, 1]

        # Raw
        tot_r = len(df_te_rr)
        w_r = (df_te_rr['outcome'] == 1).sum()
        wr_r = (w_r / tot_r) * 100
        pf_r = (w_r * test_rr) / ((tot_r - w_r) * 1.0)
        print(f"Raw Base: Trades={tot_r}, Win Rate={wr_r:.1f}%, PF={pf_r:.2f}")

        # Consensus tiers
        for top_pct in [50, 20, 10]:
            w_cut = np.percentile(p_w, 100 - top_pct)
            t_cut = np.percentile(p_t, top_pct)
            mask = (p_w >= w_cut) & (p_t <= t_cut)
            sub = df_te_rr[mask]
            n_s = len(sub)
            if n_s < 10:
                continue
            w_s = (sub['outcome'] == 1).sum()
            wr_s = (w_s / n_s) * 100
            pf_s = (w_s * test_rr) / ((n_s - w_s) * 1.0) if (n_s - w_s) > 0 else np.nan
            print(f"  Dual Consensus Top {top_pct}%: Trades={n_s:>3d} | Win Rate={wr_s:>5.1f}% | PF={pf_s:.2f}")

if __name__ == "__main__":
    run_dual_model_ensemble()
