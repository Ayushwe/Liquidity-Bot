"""
Backtest & ROI Simulator for $1,000 Capital
Runs on Out-of-Sample Unseen Historical Data (2024 - 2025)
Asset: Gold (XAUUSD)
"""

import os
import sys
import pandas as pd
import numpy as np

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.models.predictor import LiquidityPredictiveModel

def run_roi_backtest():
    events_path = r"d:\Liquidity-Bot\reports\gold_labeled_events.csv"
    df = pd.read_csv(events_path, index_col=0, parse_dates=True)
    df = df.sort_index()

    # Out-of-sample test period: 2024-01-01 to 2025-09-30 (~21 months)
    test_df = df.loc[df.index > "2023-12-31 23:59:59"].copy()
    decisive_test = test_df[test_df["outcome_label"].isin([1, 2])].copy()
    
    # Load model and predict probabilities
    model = LiquidityPredictiveModel()
    preds = model.predict_probabilities(decisive_test)
    decisive_test["p_sweep"] = preds["p_sweep"]
    decisive_test["confidence"] = preds["confidence"]
    decisive_test["predicted_regime"] = preds["predicted_regime"]
    
    # Test configurations
    # We test:
    # 1. Conservative (Threshold >= 60% probability, 1% risk, 1:2 R:R)
    # 2. Balanced (Threshold >= 58% probability, 1% risk, 1:2.5 R:R)
    # 3. High Expectancy (Threshold >= 62% probability, 1.5% risk, 1:3 R:R)
    
    scenarios = [
        {"name": "Conservative (P>=60%, 1:2 RR, 1% Risk)", "p_thresh": 0.60, "rr": 2.0, "risk_pct": 0.01},
        {"name": "Balanced (P>=57%, 1:2.5 RR, 1% Risk)", "p_thresh": 0.57, "rr": 2.5, "risk_pct": 0.01},
        {"name": "High Selectivity (P>=62%, 1:3 RR, 1.5% Risk)", "p_thresh": 0.62, "rr": 3.0, "risk_pct": 0.015},
    ]
    
    print("================================================================================")
    print("💰 GOLD AI LIQUIDITY SWEEP BOT — BACKTEST & ROI REPORT ($1,000 CAPITAL)")
    print("   Data Period: 2024-01-01 to 2025-09-30 (21 Months Out-of-Sample)")
    print("   Initial Capital: $1,000.00 USD")
    print("================================================================================\n")
    
    spread_cost_r = 0.05  # 5% of risk lost to spread/slippage friction per trade
    
    results = []
    
    for sc in scenarios:
        capital = 1000.0
        equity_curve = [capital]
        wins = 0
        losses = 0
        trades = 0
        peak = capital
        max_dd = 0.0
        
        # Filter trades where model signals SWEEP with >= threshold probability
        sweep_signals = decisive_test[decisive_test["p_sweep"] >= sc["p_thresh"]]
        
        for idx, row in sweep_signals.iterrows():
            risk_amount = capital * sc["risk_pct"]
            trades += 1
            
            # Ground truth outcome:
            # If actual outcome_label == 1 (SWEEP), trade was a WIN!
            # If actual outcome_label == 2 (RUN), trade was a LOSS (stopped out).
            actual_outcome = row["outcome_label"]
            
            if actual_outcome == 1:
                # Win: Net reward = risk_amount * RR - spread friction
                pnl = (risk_amount * sc["rr"]) - (risk_amount * spread_cost_r)
                wins += 1
            else:
                # Loss: Lost the risk amount + spread friction
                pnl = -risk_amount - (risk_amount * spread_cost_r)
                losses += 1
                
            capital += pnl
            equity_curve.append(capital)
            
            if capital > peak:
                peak = capital
            dd = (peak - capital) / peak
            if dd > max_dd:
                max_dd = dd
                
        roi_total = ((capital - 1000.0) / 1000.0) * 100.0
        months = 21.0
        monthly_roi = roi_total / months
        win_rate = (wins / trades * 100.0) if trades > 0 else 0.0
        profit_factor = (wins * sc["rr"]) / (losses * 1.0) if losses > 0 else 0.0
        
        results.append({
            "scenario": sc["name"],
            "trades": trades,
            "wins": wins,
            "losses": losses,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "final_capital": capital,
            "net_profit": capital - 1000.0,
            "roi_total": roi_total,
            "monthly_roi": monthly_roi,
            "max_dd": max_dd * 100.0
        })
        
    for r in results:
        print(f"📌 Scenario: {r['scenario']}")
        print(f"   Trades Taken       : {r['trades']} trades (~{r['trades']/21:.1f} trades/month)")
        print(f"   Win Rate           : {r['win_rate']:.2f}% ({r['wins']} Wins / {r['losses']} Losses)")
        print(f"   Profit Factor      : {r['profit_factor']:.2f}")
        print(f"   Initial Capital    : $1,000.00")
        print(f"   Final Capital      : ${r['final_capital']:,.2f}")
        print(f"   Net Profit         : +${r['net_profit']:,.2f}")
        print(f"   Total ROI (21 Mo)  : +{r['roi_total']:.2f}%")
        print(f"   Avg Monthly Return : ~{r['monthly_roi']:.2f}% per month")
        print(f"   Max Drawdown       : -{r['max_dd']:.2f}%\n" + "-" * 75)

if __name__ == "__main__":
    run_roi_backtest()
