import os
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, precision_score, accuracy_score

def train_and_evaluate():
    csv_path = os.path.join(os.path.dirname(__file__), "extracted_zone_events_2026.csv")
    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    print(f"Loaded {len(df)} purged zone events from {df['timestamp'].min()} to {df['timestamp'].max()}")

    feature_cols = [
        "confluence_count",
        "levels_in_cluster",
        "zone_width_atr",
        "wick_ratio",
        "penetration_atr",
        "vol_ratio",
        "macro_trend"
    ]

    X = df[feature_cols].copy()
    y = df['outcome'].values
    r_returns = df['r_return'].values

    # Time-based Walk-Forward Split: First 65% Train, Last 35% Out-Of-Sample Test
    split_idx = int(len(df) * 0.65)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    r_test = r_returns[split_idx:]
    times_test = df['timestamp'].iloc[split_idx:]

    print(f"\nTrain set: {len(X_train)} events (up to {df['timestamp'].iloc[split_idx]})")
    print(f"Test set (Out-Of-Sample): {len(X_test)} events (from {times_test.iloc[0]} to {times_test.iloc[-1]})")
    print(f"Test Baseline Win Rate (All Trades): {(y_test.sum() / len(y_test)) * 100:.2f}%")

    # Train HistGradientBoosting
    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.03,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        random_state=42
    )
    model.fit(X_train, y_train)

    probs_test = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs_test)
    print(f"\nOut-Of-Sample ROC-AUC Score: {auc:.4f}")

    # Evaluate performance across different decision thresholds
    print("\n========================================================")
    print("OUT-OF-SAMPLE PERFORMANCE AT DIFFERENT ML CONFIDENCE THRESHOLDS")
    print("========================================================")
    print(f"{'Threshold':>10} | {'Trades':>7} | {'Win Rate':>9} | {'Profit Factor':>13} | {'Avg R/Trade':>12} | {'Net Return':>11}")
    print("-" * 75)

    for thresh in [0.30, 0.35, 0.40, 0.42, 0.45, 0.48, 0.50]:
        selected = (probs_test >= thresh)
        n_trades = selected.sum()
        if n_trades == 0:
            continue
        sub_y = y_test[selected]
        sub_r = r_test[selected]
        
        wr = (sub_y.sum() / n_trades) * 100
        gross_profit = sub_r[sub_r > 0].sum()
        gross_loss = abs(sub_r[sub_r < 0].sum())
        pf = (gross_profit / gross_loss) if gross_loss > 0 else np.nan
        avg_r = sub_r.mean()
        net_r = sub_r.sum()
        
        print(f"{thresh:>10.2f} | {n_trades:>7d} | {wr:>8.1f}% | {pf:>13.2f} | {avg_r:>11.2f}R | {net_r:>10.2f}R")

if __name__ == "__main__":
    train_and_evaluate()
