import os
import pandas as pd
import numpy as np
from zone_feature_pipeline import ZoneFeatureAndLabelPipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_2026 = os.path.join(base_dir, "data", "raw_2026")

    print("Loading 2026 Datasets...")
    df_5m = pd.read_csv(os.path.join(raw_2026, "XAUUSD_2026_5m.csv"))
    df_5m['Datetime'] = pd.to_datetime(df_5m['Datetime'])
    df_5m = df_5m.set_index('Datetime').sort_index()

    df_15m = pd.read_csv(os.path.join(raw_2026, "XAUUSD_2026_15m.csv"))
    df_15m['Datetime'] = pd.to_datetime(df_15m['Datetime'])
    df_15m = df_15m.set_index('Datetime').sort_index()

    df_h1 = pd.read_csv(os.path.join(raw_2026, "XAUUSD_2026_1h.csv"))
    df_h1['Datetime'] = pd.to_datetime(df_h1['Datetime'])
    df_h1 = df_h1.set_index('Datetime').sort_index()

    pipeline = ZoneFeatureAndLabelPipeline(
        spread_cost=0.30,         # $0.30 spread cost
        profit_target_atr=1.5,    # 1.5x ATR target
        time_barrier_bars=24,     # 2 hours max
        min_confluence=1
    )

    df_events = pipeline.process_dataset(df_5m, df_15m, df_h1)

    print("\n========================================================")
    print("DATASET SUMMARY & BASELINE METRICS (BEFORE ML FILTER)")
    print("========================================================")
    total_events = len(df_events)
    wins = (df_events['outcome'] == 1).sum()
    losses = (df_events['outcome'] == 0).sum()
    raw_win_rate = (wins / total_events) * 100 if total_events > 0 else 0
    avg_r = df_events['r_return'].mean()

    print(f"Total Purged Events: {total_events}")
    print(f"Base Wins: {wins} | Base Losses: {losses}")
    print(f"Base Raw Win Rate (Sequential with $0.30 spread): {raw_win_rate:.2f}%")
    print(f"Average Return (R-multiple): {avg_r:+.2f}R")

    # Feature correlation with Outcome
    feature_cols = [
        "confluence_count",
        "levels_in_cluster",
        "zone_width_atr",
        "wick_ratio",
        "penetration_atr",
        "vol_ratio",
        "macro_trend"
    ]

    print("\n--- Feature Correlation with Win Outcome ---")
    corr = df_events[feature_cols + ['outcome']].corr()['outcome'].sort_values(ascending=False)
    for feat, val in corr.items():
        if feat != 'outcome':
            print(f"  {feat:20s}: correlation = {val:+.4f}")

    # Check Win Rate by Confluence Count (Testing Claude's thesis!)
    print("\n--- Win Rate Breakdown by Confluence Count ---")
    for conf, grp in df_events.groupby('confluence_count'):
        grp_wins = (grp['outcome'] == 1).sum()
        grp_tot = len(grp)
        wr = (grp_wins / grp_tot) * 100
        print(f"  Confluence = {conf:2d} | Events: {grp_tot:3d} | Win Rate: {wr:5.1f}% | Avg R: {grp['r_return'].mean():+.2f}R")

    # Save events to CSV for inspection
    out_csv = os.path.join(os.path.dirname(__file__), "extracted_zone_events_2026.csv")
    df_events.to_csv(out_csv, index=False)
    print(f"\nSaved extracted zone events to: {out_csv}")

if __name__ == "__main__":
    main()
