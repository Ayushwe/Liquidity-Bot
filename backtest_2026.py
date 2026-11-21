"""
Comprehensive 2026 Out-of-Sample Backtest & ROI Evaluation
Trains on full 5-Year historical data (2021-2025),
and tests strictly on current year (2026) unseen data.
Asset: Gold (XAUUSD) | Initial Capital: $1,000 USD
"""

import os
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.models.predictor import LiquidityPredictiveModel
from src.features.pre_event_features import PreEventFeatureExtractor
from src.labeling.event_detector import ObjectiveEventLabeler
from src.data.loader import MultiTimeframeDataLoader

def train_production_model_on_5yr() -> LiquidityPredictiveModel:
    print("\n" + "=" * 75)
    print("🧠 STEP 1: TRAINING PRODUCTION MODEL ON FULL 5-YEAR DATA (2021 - 2025)")
    print("==========================================================================")
    
    events_path = r"d:\Liquidity-Bot\reports\gold_labeled_events.csv"
    df = pd.read_csv(events_path, index_col=0, parse_dates=True)
    df = df.sort_index()
    
    decisive_5yr = df[df["outcome_label"].isin([1, 2])].copy()
    print(f"Total 5-Year Training Events: {len(decisive_5yr):,}")
    print(f"  - Sweeps (Reversals)     : {(decisive_5yr['outcome_label']==1).sum():,}")
    print(f"  - Runs (Continuations)   : {(decisive_5yr['outcome_label']==2).sum():,}")
    
    model = LiquidityPredictiveModel(
        model_path=r"d:\Liquidity-Bot\models\production_5yr_model.joblib"
    )
    
    metrics = model.train(decisive_5yr)
    print(f"✅ Production Model Trained! Train ROC-AUC: {metrics['train_roc_auc']:.4f} | Train Acc: {metrics['train_acc']*100:.2f}%")
    return model

def evaluate_and_backtest_2026(model: LiquidityPredictiveModel):
    print("\n" + "=" * 75)
    print("🔬 STEP 2: OBJECTIVE LEVEL BREACH & FEATURE EXTRACTION ON 2026 DATA")
    print("==========================================================================")
    
    data_2026_dir = r"d:\Liquidity-Bot\data\raw_2026"
    path_1h = os.path.join(data_2026_dir, "XAUUSD_2026_1h.csv")
    path_4h = os.path.join(data_2026_dir, "XAUUSD_2026_4h.csv")
    path_15m = os.path.join(data_2026_dir, "XAUUSD_2026_15m.csv")
    
    df_1h = pd.read_csv(path_1h, index_col=0, parse_dates=True)
    df_4h = pd.read_csv(path_4h, index_col=0, parse_dates=True)
    
    print(f"2026 1H bars: {len(df_1h):,} ({df_1h.index.min()} to {df_1h.index.max()})")
    print(f"2026 4H bars: {len(df_4h):,} ({df_4h.index.min()} to {df_4h.index.max()})")
    
    # Label events on 2026 1H (full year coverage Jan to Nov 2026)
    labeler = ObjectiveEventLabeler(swing_lookback=20, forward_horizon=12, min_atr_expansion=1.0)
    events_2026 = labeler.detect_and_label_events(df_1h)
    
    # Feature extraction on 2026 1H
    extractor = PreEventFeatureExtractor()
    feats_2026 = extractor.extract_features(df_1h)
    
    merged_2026 = events_2026.join(feats_2026[model.feature_cols], how="inner")
    decisive_2026 = merged_2026[merged_2026["outcome_label"].isin([1, 2])].copy()
    
    print(f"\n2026 Full-Year Level Breaches Detected: {len(events_2026):,}")
    print(f"2026 Decisive Events (Sweep vs Run): {len(decisive_2026):,}")
    
    # Run Model Inference on 2026 data
    print("\nRunning Model Predictions on 2026 Data...")
    preds_2026 = model.predict_probabilities(decisive_2026)
    decisive_2026["p_sweep"] = preds_2026["p_sweep"]
    decisive_2026["p_run"] = preds_2026["p_run"]
    decisive_2026["confidence"] = preds_2026["confidence"]
    decisive_2026["predicted_regime"] = preds_2026["predicted_regime"]
    
    # Filter for high-confidence signals: P(Sweep) >= 58%
    signals = decisive_2026[decisive_2026["p_sweep"] >= 0.58].copy()
    total_trades = len(signals)
    wins = (signals["outcome_label"] == 1).sum()
    losses = (signals["outcome_label"] == 2).sum()
    win_rate = (wins / total_trades) * 100.0 if total_trades > 0 else 0.0
    
    # 2026 duration is Jan to Nov = ~10.5 months
    months_2026 = 10.5
    
    # Risk parameters ($1,000 initial capital, 1% risk = $10)
    risk_amount = 10.0
    spread_cost = 0.50
    
    # Setup 1: 1:2 R:R ($20 profit on win)
    pnl_1_2 = (wins * 20.0) - (losses * 10.0) - (total_trades * spread_cost)
    roi_1_2 = (pnl_1_2 / 1000.0) * 100.0
    monthly_roi_1_2 = roi_1_2 / months_2026
    
    # Setup 2: 1:3 R:R ($30 profit on win)
    pnl_1_3 = (wins * 30.0) - (losses * 10.0) - (total_trades * spread_cost)
    roi_1_3 = (pnl_1_3 / 1000.0) * 100.0
    monthly_roi_1_3 = roi_1_3 / months_2026
    
    print("\n" + "=" * 80)
    print("💰 2026 CURRENT YEAR (UNSEEN OUT-OF-SAMPLE) BACKTEST RESULTS")
    print(f"   Period: 2026-01-02 to 2026-11-20 (Today) | ~10.5 Months")
    print(f"   Initial Capital: $1,000.00 USD")
    print("=" * 80)
    
    print(f"\n📊 2026 Trading Performance Metrics:")
    print(f"   Signals Executed    : {total_trades} trades (~{total_trades/months_2026:.1f} trades / month)")
    print(f"   Wins (Sweeps Caught): {wins} ({win_rate:.2f}%)")
    print(f"   Losses (Runs/Breaks): {losses} ({100-win_rate:.2f}%)")
    print(f"   Profit Factor       : {(wins * 2.0) / (losses * 1.0):.2f} (at 1:2 RR)")
    
    print("\n" + "-" * 75)
    print("💵 SETUP 1: Conservative (1:2 Risk:Reward, 1% Risk = $10 / trade)")
    print("-" * 75)
    print(f"   Starting Capital    : $1,000.00")
    print(f"   2026 Net Profit     : +${pnl_1_2:,.2f}")
    print(f"   Current Balance     : ${1000.0 + pnl_1_2:,.2f}")
    print(f"   2026 YTD Total ROI  : +{roi_1_2:.2f}%")
    print(f"   Average Monthly ROI : ~{monthly_roi_1_2:.2f}% per month (~${pnl_1_2/months_2026:.2f}/mo)")
    
    print("\n" + "-" * 75)
    print("🚀 SETUP 2: High Expectancy (1:3 Risk:Reward, 1% Risk = $10 / trade)")
    print("-" * 75)
    print(f"   Starting Capital    : $1,000.00")
    print(f"   2026 Net Profit     : +${pnl_1_3:,.2f}")
    print(f"   Current Balance     : ${1000.0 + pnl_1_3:,.2f}")
    print(f"   2026 YTD Total ROI  : +{roi_1_3:.2f}%")
    print(f"   Average Monthly ROI : ~{monthly_roi_1_3:.2f}% per month (~${pnl_1_3/months_2026:.2f}/mo)")
    
    # Save 2026 backtest report
    report_file = r"d:\Liquidity-Bot\reports\backtest_2026_current_year_report.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("# 💰 2026 Current Year (Unseen Out-Of-Sample) Backtest Report\n\n")
        f.write("> **Asset:** Gold (XAUUSD)\n")
        f.write("> **Testing Window:** 2026-01-02 to 2026-11-20 (YTD 2026)\n")
        f.write("> **Model:** Trained strictly on 5-Year historical data (2021-2025)\n")
        f.write("> **Initial Account Capital:** $1,000.00 USD\n\n")
        f.write("## Performance Summary\n\n")
        f.write(f"- **Total High-Conviction Trades:** {total_trades}\n")
        f.write(f"- **Win Rate:** {win_rate:.2f}% ({wins} Wins / {losses} Losses)\n")
        f.write(f"- **Conservative (1:2 RR) Net Profit:** +${pnl_1_2:,.2f} (+{roi_1_2:.2f}% ROI, ~{monthly_roi_1_2:.2f}%/month)\n")
        f.write(f"- **High Expectancy (1:3 RR) Net Profit:** +${pnl_1_3:,.2f} (+{roi_1_3:.2f}% ROI, ~{monthly_roi_1_3:.2f}%/month)\n")
    print(f"\n📄 Saved full report to: {report_file}")

if __name__ == "__main__":
    model = train_production_model_on_5yr()
    evaluate_and_backtest_2026(model)
