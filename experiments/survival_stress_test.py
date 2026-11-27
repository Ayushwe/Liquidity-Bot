"""
🔥 BRUTAL SURVIVAL STRESS TEST: $100 Capital with Fixed $10 Risk Per Trade
Asset: Gold (XAUUSD) | Strict 1:2 Risk to Reward | $0.50 Spread Friction
Goal: Track month-by-month balance and identify which strategy survives and which one BLOWS OUT!

Strategies:
1. Strategy A: Current 1H Model (Swing/Day, ~1-2 trades/day)
2. Strategy B: 5M Default (Unfiltered 5M/15M, ~17 trades/day)
3. Strategy C: 5M Elite (Top 3 trades/day ranked by conviction)
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.timeframe_5m_15m.run_5m_15m_experiment import detect_and_label_5m_events, compute_15m_features
from src.data.loader import MultiTimeframeDataLoader
from src.labeling.event_detector import ObjectiveEventLabeler
from src.features.pre_event_features import PreEventFeatureExtractor
from src.models.predictor import LiquidityPredictiveModel

def run_simulation():
    print("=" * 80)
    print("💀 $100 CAPITAL BRUTAL STRESS TEST & RISK-OF-RUIN SIMULATION")
    print("   Starting Capital : $100.00 USD")
    print("   Risk Per Trade   : $10.00 (10% of initial account - High Lethality!)")
    print("   Ruin Condition   : Capital < $10.00 (Account Blown / Margin Call)")
    print("   Reward on Win    : +$20.00 (1:2 R:R) minus $0.50 spread = +$19.50")
    print("   Loss on Failure  : -$10.00 minus $0.50 spread = -$10.50")
    print("   Period Tested    : Jan 2024 to Jun 2024 (6 Months)")
    print("=" * 80)

    loader = MultiTimeframeDataLoader()
    start_date = "2024-01-01"
    end_date = "2024-06-30"

    print("\n1. Loading Data...")
    df_1h = loader.load_timeframe("1h", start_date=start_date, end_date=end_date)
    df_15m = loader.load_timeframe("15m", start_date=start_date, end_date=end_date)
    df_5m = loader.load_timeframe("5m", start_date=start_date, end_date=end_date)

    # ---------------------------------------------------------
    # STRATEGY A: Current 1H Model
    # ---------------------------------------------------------
    print("\n2. Simulating Strategy A: Current 1H Model...")
    labeler_1h = ObjectiveEventLabeler(swing_lookback=20, forward_horizon=12, min_atr_expansion=1.0)
    events_1h = labeler_1h.detect_and_label_events(df_1h)
    extractor = PreEventFeatureExtractor()
    feats_1h = extractor.extract_features(df_1h)

    model_1h = LiquidityPredictiveModel(model_path="models/production_5yr_model.joblib")
    merged_1h = events_1h.join(feats_1h[model_1h.feature_cols], how="inner")
    decisive_1h = merged_1h[merged_1h["outcome_label"].isin([1, 2])].copy()
    preds_1h = model_1h.predict_probabilities(decisive_1h)
    decisive_1h["p_sweep"] = preds_1h["p_sweep"]

    trades_strat_a = decisive_1h[decisive_1h["p_sweep"] >= 0.58].copy().sort_index()

    # ---------------------------------------------------------
    # STRATEGY B & C: 5M Setups (Default vs Elite)
    # ---------------------------------------------------------
    print("3. Simulating Strategy B & C: 5M Setups...")
    feats_15m = compute_15m_features(df_15m)
    feats_15m_avail = feats_15m.copy()
    feats_15m_avail.index = feats_15m_avail.index + pd.Timedelta(minutes=15)

    df_5m_reset = df_5m.reset_index()
    feats_15m_reset = feats_15m_avail.reset_index().rename(columns={"index": "Datetime", "Datetime": "Datetime"})
    aligned_5m = pd.merge_asof(df_5m_reset, feats_15m_reset, on="Datetime", direction="backward").set_index("Datetime")

    events_5m = detect_and_label_5m_events(df_5m, lookback=24, horizon=12)
    decisive_5m = events_5m[events_5m["outcome_label"].isin([1, 2])].copy()

    feature_cols_5m = ["upper_wick", "lower_wick", "body_ratio", "vel_3b", "vel_5b", "atr_5m", "atr_15m", "trend_15m", "vol_15m"]
    merged_5m = decisive_5m.join(aligned_5m[["atr_15m", "trend_15m", "vol_15m"]], how="inner").dropna(subset=feature_cols_5m)

    saved_5m = joblib.load("experiments/timeframe_5m_15m/model_5m_15m.joblib")
    model_5m = saved_5m["model"]
    merged_5m["p_sweep"] = model_5m.predict_proba(merged_5m[feature_cols_5m].values)[:, 1]

    # Strategy B: All 5M signals >= 0.58
    trades_strat_b = merged_5m[merged_5m["p_sweep"] >= 0.58].copy().sort_index()

    # Strategy C: Elite 5M (P >= 0.60, Max 3 trades per day)
    merged_5m["date"] = merged_5m.index.date
    sub_c = merged_5m[merged_5m["p_sweep"] >= 0.60].copy()
    sub_c["daily_rank"] = sub_c.groupby("date")["p_sweep"].rank(ascending=False, method="first")
    trades_strat_c = sub_c[sub_c["daily_rank"] <= 3].copy().sort_index()

    # ---------------------------------------------------------
    # EXECUTE SIMULATION ENGINE
    # ---------------------------------------------------------
    def simulate_account(trades_df: pd.DataFrame, strat_name: str):
        balance = 100.0
        peak_balance = 100.0
        max_drawdown = 0.0
        history = []
        blown = False
        blown_date = None
        blown_month = None

        win_dollars = 19.50 # $20 win - $0.50 spread
        loss_dollars = 10.50 # $10 loss - $0.50 spread

        # Monthly tracking
        monthly_balances = {}

        for idx, row in trades_df.iterrows():
            curr_month = idx.strftime("%Y-%m")
            
            if balance < 10.0:
                if not blown:
                    blown = True
                    blown_date = str(idx)[:16]
                    blown_month = curr_month
                continue

            is_win = (row["outcome_label"] == 1)
            if is_win:
                balance += win_dollars
            else:
                balance -= loss_dollars

            if balance > peak_balance:
                peak_balance = balance
            dd = (peak_balance - balance) / peak_balance * 100.0
            if dd > max_drawdown:
                max_drawdown = dd

            monthly_balances[curr_month] = balance

        final_status = "BLOWN OUT 💀" if blown else "SURVIVED 🏆"
        return {
            "name": strat_name,
            "total_trades": len(trades_df),
            "final_balance": balance,
            "peak_balance": peak_balance,
            "max_drawdown": max_drawdown,
            "blown": blown,
            "blown_date": blown_date,
            "blown_month": blown_month,
            "monthly_balances": monthly_balances,
            "status": final_status
        }

    res_a = simulate_account(trades_strat_a, "Strategy 1: Current 1H Model")
    res_b = simulate_account(trades_strat_b, "Strategy 2: Default 5M Setup (Unfiltered)")
    res_c = simulate_account(trades_strat_c, "Strategy 3: Elite 5M Setup (Max 3/Day)")

    # ---------------------------------------------------------
    # PRINT RESULTS
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("🏆 FINAL SURVIVAL RESULTS (Starting Balance: $100.00)")
    print("=" * 80)

    for res in [res_a, res_b, res_c]:
        print(f"\n👉 {res['name']}")
        print(f"   Status          : {res['status']}")
        if res['blown']:
            print(f"   BLOW OUT TIME   : {res['blown_date']} (in month {res['blown_month']})")
            print(f"   Peak Before Die : ${res['peak_balance']:,.2f}")
        else:
            print(f"   Final Capital   : ${res['final_balance']:,.2f}")
            print(f"   Peak Capital    : ${res['peak_balance']:,.2f}")
            print(f"   Max Drawdown    : {res['max_drawdown']:.1f}%")
            print(f"   Total Trades    : {res['total_trades']}")
        
        print("   Month-End Balance Progression:")
        for m, b in res["monthly_balances"].items():
            print(f"     - {m}: ${b:,.2f}")

    # Generate Markdown Table Report
    report_file = os.path.join(os.path.dirname(__file__), "survival_test_report.md")
    all_months = sorted(list(set(list(res_a["monthly_balances"].keys()) + list(res_b["monthly_balances"].keys()) + list(res_c["monthly_balances"].keys()))))

    with open(report_file, "w", encoding="utf-8") as f:
        f.write("# 💀 $100 Capital Brutal Stress Test & Risk-of-Ruin Report\n\n")
        f.write("> **Initial Balance:** $100.00 USD | **Fixed Risk:** $10.00 per trade (10% Risk)\n")
        f.write("> **Ruin Condition:** Capital < $10.00 (Account Liquidation)\n")
        f.write("> **Testing Window:** Jan 2024 to Jun 2024 (6 Months Continuous Execution)\n\n")

        f.write("## 1. Survival Verdict\n\n")
        f.write("| Strategy | Starting | Total Trades | Status | Blowout Month | Final Balance |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for res in [res_a, res_b, res_c]:
            f.write(f"| **{res['name']}** | $100.00 | {res['total_trades']} | **{res['status']}** | {res['blown_month'] or 'NEVER'} | **${res['final_balance']:,.2f}** |\n")

        f.write("\n## 2. Month-By-Month Capital Progression ($100 Account)\n\n")
        f.write("| Month | Strategy 1 (Current 1H) | Strategy 2 (Default 5M) | Strategy 3 (Elite 5M) |\n")
        f.write("| :--- | :--- | :--- | :--- |\n")
        for m in all_months:
            b_a = f"${res_a['monthly_balances'].get(m, 0):,.2f}" if m in res_a['monthly_balances'] else "N/A"
            b_b = f"${res_b['monthly_balances'].get(m, 0):,.2f}" if m in res_b['monthly_balances'] else "DEAD 💀"
            b_c = f"${res_c['monthly_balances'].get(m, 0):,.2f}" if m in res_c['monthly_balances'] else "N/A"
            f.write(f"| **{m}** | {b_a} | {b_b} | {b_c} |\n")

    print(f"\n📄 Saved full report to: {report_file}")

if __name__ == "__main__":
    run_simulation()
