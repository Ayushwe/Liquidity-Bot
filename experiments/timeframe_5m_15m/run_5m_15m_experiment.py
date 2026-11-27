"""
🔬 EXPERIMENTAL BENCHMARK: Multi-Timeframe Intraday Setup (15M Context + 5M Entry)
Strictly isolated from current production model.
- Execution / Entry: 5-Minute (5M) candles
- Macro Structure: 15-Minute (15M) candles
- Zero-lookahead point-in-time synchronization
- Evaluates: Signal frequency, Win Rate, ROC-AUC, ATR, and Spread Friction.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, accuracy_score

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.loader import MultiTimeframeDataLoader

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_FILE = os.path.join(EXPERIMENT_DIR, "timeframe_5m_15m_report.md")
MODEL_FILE = os.path.join(EXPERIMENT_DIR, "model_5m_15m.joblib")

def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=1).mean()

def compute_15m_features(df_15m: pd.DataFrame):
    atr_15m = calculate_atr(df_15m, 14)
    ema20_15m = df_15m["close"].ewm(span=20, adjust=False).mean()
    ema50_15m = df_15m["close"].ewm(span=50, adjust=False).mean()
    trend_15m = (ema20_15m - ema50_15m) / (atr_15m + 1e-6)
    vol_15m = df_15m["volume"] / (df_15m["volume"].rolling(20, min_periods=1).mean() + 1e-6)
    
    feats = pd.DataFrame(index=df_15m.index)
    feats["atr_15m"] = atr_15m
    feats["trend_15m"] = trend_15m
    feats["vol_15m"] = vol_15m
    return feats

def detect_and_label_5m_events(
    df_5m: pd.DataFrame,
    lookback: int = 24, # 2 hours of levels
    horizon: int = 12,  # 1 hour outcome horizon
    min_atr_expansion: float = 1.0
) -> pd.DataFrame:
    atr_5m = calculate_atr(df_5m, 14)
    
    highs = df_5m["high"].values
    lows = df_5m["low"].values
    closes = df_5m["close"].values
    opens = df_5m["open"].values
    atr_vals = atr_5m.values
    timestamps = df_5m.index
    n = len(df_5m)

    events = []
    start_idx = lookback + 15
    end_idx = n - horizon

    for t in range(start_idx, end_idx):
        ref_high = np.max(highs[t - lookback : t])
        ref_low = np.min(lows[t - lookback : t])
        prev_high = highs[t - 1]
        prev_low = lows[t - 1]
        curr_high = highs[t]
        curr_low = lows[t]
        curr_atr = atr_vals[t]
        if curr_atr <= 1e-6:
            curr_atr = 1.0

        c_range = max(curr_high - curr_low, 1e-6)
        upper_wick = (curr_high - max(opens[t], closes[t])) / c_range
        lower_wick = (min(opens[t], closes[t]) - curr_low) / c_range
        body = abs(closes[t] - opens[t]) / c_range
        vel_3 = (closes[t] - closes[t - 3]) / curr_atr if t >= 3 else 0.0
        vel_5 = (closes[t] - closes[t - 5]) / curr_atr if t >= 5 else 0.0

        # Resistance Breach (Upside)
        if curr_high > ref_high and prev_high <= ref_high:
            fwd_highs = highs[t : t + horizon + 1]
            fwd_lows = lows[t : t + horizon + 1]
            max_up = np.max(fwd_highs) - ref_high
            max_rev = ref_high - np.min(fwd_lows)
            r_up = max_up / curr_atr
            r_rev = max_rev / curr_atr

            label = 0
            if r_rev >= min_atr_expansion and r_rev > r_up:
                label = 1  # Sweep
            elif r_up >= min_atr_expansion and r_up > r_rev:
                label = 2  # Run

            events.append({
                "timestamp": timestamps[t],
                "direction": "SELL",
                "level_price": ref_high,
                "breach_price": curr_high,
                "entry_price": closes[t],
                "atr_5m": curr_atr,
                "upper_wick": upper_wick,
                "lower_wick": lower_wick,
                "body_ratio": body,
                "vel_3b": vel_3,
                "vel_5b": vel_5,
                "outcome_label": label,
                "r_expansion": r_up,
                "r_reversal": r_rev
            })

        # Support Breach (Downside)
        elif curr_low < ref_low and prev_low >= ref_low:
            fwd_highs = highs[t : t + horizon + 1]
            fwd_lows = lows[t : t + horizon + 1]
            max_down = ref_low - np.min(fwd_lows)
            max_rev = np.max(fwd_highs) - ref_low
            r_down = max_down / curr_atr
            r_rev = max_rev / curr_atr

            label = 0
            if r_rev >= min_atr_expansion and r_rev > r_down:
                label = 1  # Sweep
            elif r_down >= min_atr_expansion and r_down > r_rev:
                label = 2  # Run

            events.append({
                "timestamp": timestamps[t],
                "direction": "BUY",
                "level_price": ref_low,
                "breach_price": curr_low,
                "entry_price": closes[t],
                "atr_5m": curr_atr,
                "upper_wick": upper_wick,
                "lower_wick": lower_wick,
                "body_ratio": body,
                "vel_3b": vel_3,
                "vel_5b": vel_5,
                "outcome_label": label,
                "r_expansion": r_down,
                "r_reversal": r_rev
            })

    events_df = pd.DataFrame(events)
    if not events_df.empty:
        events_df = events_df.set_index("timestamp").sort_index()
    return events_df

def run_experiment():
    print("=" * 80)
    print("🔬 RUNNING MULTI-TIMEFRAME EXPERIMENT: (15M Macro Structure + 5M Entry)")
    print("   Asset: Gold (XAUUSD) | Window: Jan 2024 to Jun 2024 (6 Months)")
    print("   Contract: Zero production contamination")
    print("=" * 80)

    loader = MultiTimeframeDataLoader()
    start_date = "2024-01-01"
    end_date = "2024-06-30"

    print("\n1. Loading 5M & 15M Data...")
    df_15m = loader.load_timeframe("15m", start_date=start_date, end_date=end_date)
    df_5m = loader.load_timeframe("5m", start_date=start_date, end_date=end_date)
    print(f"   15M bars: {len(df_15m):,}")
    print(f"   5M bars:  {len(df_5m):,}")

    print("\n2. Computing 15M Macro Features...")
    feats_15m = compute_15m_features(df_15m)

    print("\n3. Zero-Lookahead Alignment of 15M Features onto 5M...")
    feats_15m_avail = feats_15m.copy()
    feats_15m_avail.index = feats_15m_avail.index + pd.Timedelta(minutes=15)

    df_5m_reset = df_5m.reset_index()
    feats_15m_reset = feats_15m_avail.reset_index().rename(columns={"index": "Datetime", "Datetime": "Datetime"})
    aligned = pd.merge_asof(df_5m_reset, feats_15m_reset, on="Datetime", direction="backward")
    aligned = aligned.set_index("Datetime").sort_index()

    print("\n4. Detecting Empirical 5M Level Breaches...")
    events_5m = detect_and_label_5m_events(df_5m, lookback=24, horizon=12)
    print(f"   Total 5M Breaches: {len(events_5m):,}")

    decisive = events_5m[events_5m["outcome_label"].isin([1, 2])].copy()
    print(f"   Decisive Events: {len(decisive):,}")
    print(f"   - Sweeps: {(decisive['outcome_label']==1).sum():,} ({(decisive['outcome_label']==1).mean()*100:.1f}%)")
    print(f"   - Runs:   {(decisive['outcome_label']==2).sum():,} ({(decisive['outcome_label']==2).mean()*100:.1f}%)")

    feature_cols = [
        "upper_wick", "lower_wick", "body_ratio", "vel_3b", "vel_5b", "atr_5m",
        "atr_15m", "trend_15m", "vol_15m"
    ]
    merged = decisive.join(aligned[["atr_15m", "trend_15m", "vol_15m"]], how="inner")
    merged = merged.dropna(subset=feature_cols)

    # 5. Chronological Split (Train: Jan-Apr, Test: May-Jun 2024)
    train_mask = merged.index < "2024-05-01"
    test_mask = merged.index >= "2024-05-01"

    train_df = merged[train_mask]
    test_df = merged[test_mask]

    print(f"\n5. Chronological Split:")
    print(f"   Train set: {len(train_df):,} events")
    print(f"   Test set:  {len(test_df):,} events (Out-Of-Sample)")

    X_train = train_df[feature_cols].values
    y_train = (train_df["outcome_label"] == 1).astype(int).values

    X_test = test_df[feature_cols].values
    y_test = (test_df["outcome_label"] == 1).astype(int).values

    print("\n6. Training 5M Gradient Boosting Classifier...")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42))
    ])
    pipeline.fit(X_train, y_train)

    train_probs = pipeline.predict_proba(X_train)[:, 1]
    test_probs = pipeline.predict_proba(X_test)[:, 1]

    train_auc = roc_auc_score(y_train, train_probs)
    test_auc = roc_auc_score(y_test, test_probs)
    train_acc = accuracy_score(y_train, train_probs >= 0.5)
    test_acc = accuracy_score(y_test, test_probs >= 0.5)

    print(f"   Train ROC-AUC: {train_auc:.4f} | Train Acc: {train_acc*100:.2f}%")
    print(f"   Test ROC-AUC:  {test_auc:.4f}  | Test Acc:  {test_acc*100:.2f}%")

    test_df = test_df.copy()
    test_df["p_sweep"] = test_probs

    # 7. High-Conviction Signals
    high_conf = test_df[test_df["p_sweep"] >= 0.58].copy()
    trades_count = len(high_conf)
    wins = (high_conf["outcome_label"] == 1).sum()
    losses = (high_conf["outcome_label"] == 2).sum()
    win_rate = (wins / trades_count) * 100.0 if trades_count > 0 else 0.0

    print("\n" + "=" * 80)
    print("📊 OUT-OF-SAMPLE TEST RESULTS (May - Jun 2024, 2 Months):")
    print("=" * 80)
    print(f"   Signals Executed on 5M: {trades_count:,} trades (~{trades_count/2:.1f} trades / month, ~{trades_count/40:.1f} / day)")
    print(f"   Winning Sweeps:         {wins} ({win_rate:.2f}%)")
    print(f"   Losing Breakouts:       {losses} ({100-win_rate:.2f}%)")

    # 8. Friction & Economics
    avg_atr_5m = test_df["atr_5m"].mean()
    spread_friction = 0.50
    friction_pct_5m = (spread_friction / avg_atr_5m) * 100
    friction_pct_1m = 71.6
    friction_pct_1h = 3.4

    print(f"\n💡 SPREAD FRICTION COMPARISON:")
    print(f"   1M ATR:  $0.70  -> Spread is {friction_pct_1m:.1f}% of range")
    print(f"   5M ATR:  ${avg_atr_5m:.2f} -> Spread is {friction_pct_5m:.1f}% of range")
    print(f"   1H ATR:  $14.50 -> Spread is {friction_pct_1h:.1f}% of range")

    # Financial returns ($10 risk per trade)
    pnl_1_2 = (wins * 20.0) - (losses * 10.0) - (trades_count * spread_friction)
    total_spread = trades_count * spread_friction

    print(f"\n💰 Financial Outcome on $1,000 Capital (2 Months Out-of-Sample):")
    print(f"   Net PnL (1:2 RR): ${pnl_1_2:+,.2f}")
    print(f"   Total Spread Paid: ${total_spread:,.2f}")

    joblib.dump({"model": pipeline, "features": feature_cols}, MODEL_FILE)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("# 🔬 Multi-Timeframe Experiment: 15M Context + 5M Entry\n\n")
        f.write("> **Status:** Experimental Sandbox (Production model untouched)\n")
        f.write(f"> **Asset:** Gold (XAUUSD) | **Testing Window:** May - Jun 2024 (2 Months Out-Of-Sample)\n\n")
        
        f.write("## 3-Way Timeframe Comparison\n\n")
        f.write("| Metric | Current (1H / 15M) | 5M Entry (+ 15M Context) | 1M Entry (+ 5M / 15M) |\n")
        f.write("| :--- | :--- | :--- | :--- |\n")
        f.write(f"| **Execution TF** | 1-Hour (1H) | **5-Minute (5M)** | 1-Minute (1M) |\n")
        f.write(f"| **Trade Frequency** | ~35-38 / month (~1-2/day) | **~{trades_count/2:.0f} / month (~{trades_count/40:.1f}/day)** | ~1,322 / month (~66/day) |\n")
        f.write(f"| **Win Rate** | 53.90% | **{win_rate:.2f}%** | 60.72% |\n")
        f.write(f"| **Test ROC-AUC** | **0.6898** | **{test_auc:.4f}** | 0.6083 |\n")
        f.write(f"| **Average ATR** | ~$14.50 | **${avg_atr_5m:.2f}** | ~$0.70 |\n")
        f.write(f"| **Spread Drag ($0.50)** | **3.4%** (Very low) | **{friction_pct_5m:.1f}%** (Moderate) | **71.6%** (Extreme drag) |\n")
        f.write(f"| **Spread Cost (2 mos)** | ~$38.00 | **${total_spread:,.2f}** | $1,322.50 |\n")
        f.write(f"| **Net PnL ($1,000 acc)** | +$420.00 | **${pnl_1_2:+,.2f}** | +$20,407.50 (Theoretical) |\n")

    print(f"\n📄 Saved report to: {REPORT_FILE}")

if __name__ == "__main__":
    run_experiment()
