import os
import time
import numpy as np
import pandas as pd
from fast_5yr_zone_pipeline import Fast5YrZonePipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, precision_score, classification_report
import joblib

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_dir = os.path.join(base_dir, "data", "raw")
    raw_2026_dir = os.path.join(base_dir, "data", "raw_2026")

    print("=================================================================")
    print("PHASE 1: EXTRACTING DYNAMIC ZONE SWEEP EVENTS FROM 5-YEAR DATA")
    print("=================================================================")
    
    # 1. Load 5Y Data
    t0 = time.time()
    df_5y_5m = pd.read_csv(os.path.join(raw_dir, "XAUUSD_5Y_5m.csv"))
    df_5y_5m['Datetime'] = pd.to_datetime(df_5y_5m['Datetime'])
    df_5y_5m = df_5y_5m.set_index('Datetime').sort_index()

    df_5y_15m = pd.read_csv(os.path.join(raw_dir, "XAUUSD_5Y_15m.csv"))
    df_5y_15m['Datetime'] = pd.to_datetime(df_5y_15m['Datetime'])
    df_5y_15m = df_5y_15m.set_index('Datetime').sort_index()

    df_5y_1h = pd.read_csv(os.path.join(raw_dir, "XAUUSD_5Y_1h.csv"))
    df_5y_1h['Datetime'] = pd.to_datetime(df_5y_1h['Datetime'])
    df_5y_1h = df_5y_1h.set_index('Datetime').sort_index()
    print(f"Loaded 5Y data ({len(df_5y_5m):,} 5M bars) in {time.time()-t0:.1f}s")

    pipeline = Fast5YrZonePipeline(
        spread_cost=0.30,         # $0.30 spread cost
        risk_reward_ratio=1.2,    # 1:1.2 R:R
        time_barrier_bars=24,     # 2 hours max
        min_confluence=2          # Require at least 2 confluent levels
    )

    events_5y = pipeline.process_and_extract_events(df_5y_5m, df_5y_15m, df_5y_1h)
    print(f"\nTotal 5-Year Training Events: {len(events_5y):,}")
    wins_5y = (events_5y['outcome'] == 1).sum()
    print(f"5-Year Base Wins: {wins_5y} ({(wins_5y / len(events_5y))*100:.1f}%) | Losses: {len(events_5y) - wins_5y}")

    print("\n=================================================================")
    print("PHASE 2: EXTRACTING DYNAMIC ZONE SWEEP EVENTS FROM 2026 TEST DATA")
    print("=================================================================")
    
    df_26_5m = pd.read_csv(os.path.join(raw_2026_dir, "XAUUSD_2026_5m.csv"))
    df_26_5m['Datetime'] = pd.to_datetime(df_26_5m['Datetime'])
    df_26_5m = df_26_5m.set_index('Datetime').sort_index()

    df_26_15m = pd.read_csv(os.path.join(raw_2026_dir, "XAUUSD_2026_15m.csv"))
    df_26_15m['Datetime'] = pd.to_datetime(df_26_15m['Datetime'])
    df_26_15m = df_26_15m.set_index('Datetime').sort_index()

    df_26_1h = pd.read_csv(os.path.join(raw_2026_dir, "XAUUSD_2026_1h.csv"))
    df_26_1h['Datetime'] = pd.to_datetime(df_26_1h['Datetime'])
    df_26_1h = df_26_1h.set_index('Datetime').sort_index()

    events_2026 = pipeline.process_and_extract_events(df_26_5m, df_26_15m, df_26_1h)
    print(f"\nTotal 2026 Out-Of-Sample Test Events: {len(events_2026):,}")

    feature_cols = [
        "confluence_count",
        "levels_in_cluster",
        "zone_width_atr",
        "wick_ratio",
        "penetration_atr",
        "vol_ratio",
        "macro_trend"
    ]

    X_train = events_5y[feature_cols].copy()
    y_train = events_5y['outcome'].values

    X_test = events_2026[feature_cols].copy()
    y_test = events_2026['outcome'].values

    print("\n=================================================================")
    print("PHASE 3: TRAINING GRADIENT BOOSTING MODEL ON 5-YEAR DATA")
    print("=================================================================")
    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.03,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Save trained model
    model_save_path = os.path.join(os.path.dirname(__file__), "model_5yr_dynamic_zones.joblib")
    joblib.dump(model, model_save_path)
    print(f"Model trained and saved to: {model_save_path}")

    # Predict on 2026 Test Data
    probs_2026 = model.predict_proba(X_test)[:, 1]
    auc_2026 = roc_auc_score(y_test, probs_2026)
    print(f"2026 Out-Of-Sample ROC-AUC Score: {auc_2026:.4f}")

    print("\n=================================================================")
    print("PHASE 4: 2026 PERFORMANCE & CAPITAL SURVIVAL SIMULATION ($100 START)")
    print("=================================================================")
    
    events_2026['pred_prob'] = probs_2026

    # Test survival across different confidence cutoffs
    for thresh in [0.40, 0.43, 0.46, 0.48]:
        selected = events_2026[events_2026['pred_prob'] >= thresh].copy()
        n_trades = len(selected)
        if n_trades == 0:
            continue
        
        wins = (selected['outcome'] == 1).sum()
        losses = (selected['outcome'] == 0).sum()
        wr = (wins / n_trades) * 100
        pf = (wins * 1.2) / (losses * 1.0) if losses > 0 else 0

        # Simulate Account Balance with $100 starting balance
        # We test:
        # 1. Conservative Risk: $2 per trade (2%)
        # 2. Aggressive Risk: $5 per trade (5%)
        # 3. Old High Risk: $10 per trade (10%)
        
        def simulate_balance(risk_amount):
            balance = 100.0
            peak = 100.0
            max_dd_dollars = 0.0
            blown = False
            for _, r in selected.iterrows():
                if balance <= risk_amount:
                    blown = True
                    break
                pnl = (risk_amount * 1.2) if r['outcome'] == 1 else -risk_amount
                balance += pnl
                if balance > peak:
                    peak = balance
                dd = peak - balance
                if dd > max_dd_dollars:
                    max_dd_dollars = dd
            max_dd_pct = (max_dd_dollars / peak) * 100 if peak > 0 else 0
            return balance, peak, max_dd_pct, blown

        bal_2, peak_2, dd_2, blown_2 = simulate_balance(2.0)
        bal_5, peak_5, dd_5, blown_5 = simulate_balance(5.0)
        bal_10, peak_10, dd_10, blown_10 = simulate_balance(10.0)

        print(f"\n--- Decision Threshold: P >= {thresh:.2f} ---")
        print(f"Trades: {n_trades} | Wins: {wins} | Losses: {losses} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f}")
        print(f"  * 2% Risk ($2/trade)  : Final = ${bal_2:6.2f} (Peak: ${peak_2:6.2f}, Max DD: {dd_2:4.1f}%) | Blown: {blown_2}")
        print(f"  * 5% Risk ($5/trade)  : Final = ${bal_5:6.2f} (Peak: ${peak_5:6.2f}, Max DD: {dd_5:4.1f}%) | Blown: {blown_5}")
        print(f"  * 10% Risk ($10/trade): Final = ${bal_10:6.2f} (Peak: ${peak_10:6.2f}, Max DD: {dd_10:4.1f}%) | Blown: {blown_10}")

if __name__ == "__main__":
    main()
