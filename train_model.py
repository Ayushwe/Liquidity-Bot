"""
Train the Liquidity Sweep / Run Predictive Model on 5-Year Empirical Gold Events
Strict Chronological Train / Out-of-Sample Split (No Data Leakage)
"""

import sys
import os
import pandas as pd
import numpy as np

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.models.predictor import LiquidityPredictiveModel

def main():
    events_path = r"d:\Liquidity-Bot\reports\gold_labeled_events.csv"
    if not os.path.exists(events_path):
        print(f"Error: Labeled events not found at {events_path}. Run run_research.py first.")
        return
        
    print("==================================================================")
    print("🧠 TRAINING LIQUIDITY SWEEP PREDICTIVE ENGINE (STAGE 4)")
    print("   Asset: Gold (XAUUSD)")
    print("   Source: 5 Years of Empirical Level Breach Events (2021 - 2025)")
    print("==================================================================")
    
    df = pd.read_csv(events_path, index_col=0, parse_dates=True)
    df.index.name = "timestamp"
    df = df.sort_index()
    
    # Filter for decisive outcomes: 1 (Sweep) vs 2 (Run)
    decisive = df[df["outcome_label"].isin([1, 2])].copy()
    print(f"Total Decisive Events: {len(decisive):,}")
    
    # Chronological Split (Anti-leakage contract from ECC mle-workflow)
    # Train: 2021-01-01 to 2023-12-31 (3 years)
    # Out-of-sample Test: 2024-01-01 to 2025-09-30 (Nearly 2 years unseen)
    train_split_date = "2023-12-31 23:59:59"
    train_df = decisive.loc[decisive.index <= pd.to_datetime(train_split_date)]
    test_df = decisive.loc[decisive.index > pd.to_datetime(train_split_date)]
    
    print(f"\n📅 Chronological Split:")
    print(f"   Train (2021-2023): {len(train_df):,} events (Sweeps: {(train_df['outcome_label']==1).sum():,}, Runs: {(train_df['outcome_label']==2).sum():,})")
    print(f"   Test  (2024-2025): {len(test_df):,} events (Sweeps: {(test_df['outcome_label']==1).sum():,}, Runs: {(test_df['outcome_label']==2).sum():,})")
    
    # The top empirical statistically significant features discovered in Stage 2/3
    feature_cols = [
        "approach_velocity_3b",
        "approach_velocity_5b",
        "candle_body_ratio",
        "upper_wick_ratio",
        "lower_wick_ratio",
        "pre_event_rsi",
        "bollinger_bandwidth",
        "atr_compression_ratio",
        "pre_event_volume_ratio"
    ]
    
    model = LiquidityPredictiveModel(feature_cols=feature_cols)
    print("\nTraining Calibrated HistGradientBoosting Classifier...")
    metrics = model.train(train_df, val_df=test_df)
    
    print("\n" + "=" * 60)
    print("📊 OUT-OF-SAMPLE TEST PERFORMANCE METRICS (2024 - 2025)")
    print("=" * 60)
    print(f"  ROC-AUC Score    : {metrics['roc_auc']:.4f}")
    print(f"  Brier Loss Score : {metrics['brier_score']:.4f} (lower is better calibrated)")
    print(f"  Test Accuracy    : {metrics['accuracy']*100:.2f}%")
    print(f"  Log Loss         : {metrics['log_loss']:.4f}")
    print(f"  Model Saved To   : {model.model_path}")
    
    # Run test prediction on the last 5 out-of-sample events
    sample_preds = model.predict_probabilities(test_df.iloc[-5:])
    print("\n🔍 Live Prediction Sample (Last 5 Unseen Events):")
    for ts, row in sample_preds.iterrows():
        print(f"  {str(ts)[:16]} | Predicted: {row['predicted_regime']:5s} | P(Sweep): {row['p_sweep']*100:5.1f}% | P(Run): {row['p_run']*100:5.1f}% | Conf: {row['confidence']*100:4.1f}%")

if __name__ == "__main__":
    main()
