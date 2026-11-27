"""
Full 1-Year Empirical Analysis of Stop Hunts vs Direction Accuracy
Period: Full Year 2024 (Jan 1, 2024 to Dec 31, 2024)
Timeframe: 5-Minute Entry + 15-Minute Context
Model: Finalized 5M Model (P >= 0.68, Max 3 trades/day Causal FIFO)
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.abspath("."))

from experiments.timeframe_5m_15m.run_5m_15m_experiment import detect_and_label_5m_events, compute_15m_features
from src.data.loader import MultiTimeframeDataLoader

def run_full_year_analysis():
    print("=" * 80)
    print("🔬 1-FULL-YEAR EMPIRICAL ANALYSIS: RIGHT DIRECTION VS STOP LOSS HUNTED")
    print("   Asset: Gold (XAUUSD) | Window: Full Year 2024 (Jan 2 to Dec 30, 2024)")
    print("   Setup: 5M Execution + 15M Context | Rule: P >= 68%, FIFO Max 3 Trades/Day")
    print("=" * 80)

    loader = MultiTimeframeDataLoader()
    start_date = "2024-01-01"
    end_date = "2024-12-31"

    print("\n1. Loading Full 1-Year 5M & 15M Data...")
    df_15m = loader.load_timeframe("15m", start_date=start_date, end_date=end_date)
    df_5m = loader.load_timeframe("5m", start_date=start_date, end_date=end_date)
    print(f"   15M Bars: {len(df_15m):,}")
    print(f"   5M Bars:  {len(df_5m):,}")

    print("\n2. Computing 15M Macro Structure & Synchronizing onto 5M (0-Lookahead)...")
    feats_15m = compute_15m_features(df_15m)
    feats_15m.index += pd.Timedelta(minutes=15)

    df_5m_reset = df_5m.reset_index()
    feats_15m_reset = feats_15m.reset_index().rename(columns={"index": "Datetime", "Datetime": "Datetime"})
    aligned = pd.merge_asof(df_5m_reset, feats_15m_reset, on="Datetime", direction="backward").set_index("Datetime")

    print("\n3. Detecting 5M Level Breaches across 2024...")
    events_5m = detect_and_label_5m_events(df_5m, lookback=24, horizon=12)
    decisive = events_5m[events_5m["outcome_label"].isin([1, 2])].copy()
    print(f"   Total Decisive Level Breaches: {len(decisive):,}")

    feature_cols = ["upper_wick", "lower_wick", "body_ratio", "vel_3b", "vel_5b", "atr_5m", "atr_15m", "trend_15m", "vol_15m"]
    merged = decisive.join(aligned[["atr_15m", "trend_15m", "vol_15m"]], how="inner").dropna(subset=feature_cols)

    saved = joblib.load("experiments/timeframe_5m_15m/model_5m_15m.joblib")
    model = saved["model"]
    merged["p_sweep"] = model.predict_proba(merged[feature_cols].values)[:, 1]

    # Causal FIFO streaming: P >= 0.68, Max 3 trades/day
    print("\n4. Running Real-Time Causal Streaming Selection (P >= 68%, Max 3/day)...")
    taken = []
    daily_count = {}
    for idx, r in merged.iterrows():
        d = idx.date()
        if d not in daily_count:
            daily_count[d] = 0
        if r["p_sweep"] >= 0.68 and daily_count[d] < 3:
            daily_count[d] += 1
            taken.append(r)

    df_trades = pd.DataFrame(taken)
    total_trades = len(df_trades)
    print(f"   Total Trades Executed in Full Year 2024: {total_trades:,} (~{total_trades/12:.1f} trades/month, ~{total_trades/250:.1f} trades/day)")

    # 5. Strict Bar-by-Bar Sequential Path Verification
    print("\n5. Running Strict Bar-by-Bar Sequential Path Verification...")
    direct_wins = 0
    sl_first_then_tp = 0
    pure_wrong = 0
    timeouts = 0

    monthly_stats = {}

    for idx, r in df_trades.iterrows():
        ts = idx
        direction = r["direction"]
        breach = r["breach_price"]
        entry = r["entry_price"]
        atr = r["atr_5m"]
        m_str = ts.strftime("%Y-%m")
        if m_str not in monthly_stats:
            monthly_stats[m_str] = {"total": 0, "direct_wins": 0, "sl_first_then_tp": 0, "pure_wrong": 0, "timeouts": 0}
        monthly_stats[m_str]["total"] += 1

        if direction == "SELL":
            sl = round(breach + 0.2 * atr, 2)
            risk = max(sl - entry, 0.5)
            tp = round(entry - (risk * 2.0), 2)
        else:
            sl = round(breach - 0.2 * atr, 2)
            risk = max(entry - sl, 0.5)
            tp = round(entry + (risk * 2.0), 2)

        pos = df_5m.index.get_loc(ts)
        # 24 bars forward (2 hours evaluation window)
        fwd = df_5m.iloc[pos+1 : pos+25]

        sl_bar = -1
        tp_bar = -1

        for i, (f_ts, f_row) in enumerate(fwd.iterrows()):
            h, l = f_row["high"], f_row["low"]
            if direction == "SELL":
                if sl_bar == -1 and h >= sl:
                    sl_bar = i
                if tp_bar == -1 and l <= tp:
                    tp_bar = i
            else:
                if sl_bar == -1 and l <= sl:
                    sl_bar = i
                if tp_bar == -1 and h >= tp:
                    tp_bar = i

        if tp_bar != -1 and (sl_bar == -1 or tp_bar < sl_bar):
            direct_wins += 1
            monthly_stats[m_str]["direct_wins"] += 1
        elif sl_bar != -1 and tp_bar != -1 and tp_bar > sl_bar:
            sl_first_then_tp += 1
            monthly_stats[m_str]["sl_first_then_tp"] += 1
        elif sl_bar != -1 and tp_bar == -1:
            pure_wrong += 1
            monthly_stats[m_str]["pure_wrong"] += 1
        else:
            timeouts += 1
            monthly_stats[m_str]["timeouts"] += 1

    total_right_direction = direct_wins + sl_first_then_tp

    print("\n" + "=" * 80)
    print("📊 FULL 1-YEAR (2024) EMPIRICAL BREAKDOWN:")
    print("=" * 80)
    print(f"Total Trades Taken                             : {total_trades}")
    print(f"1. Direct Clean Wins (Target Hit First)        : {direct_wins} ({direct_wins/total_trades*100:.1f}%)")
    print(f"2. STOP HUNTED (Direction Sahi Thi, Par SL Uda): {sl_first_then_tp} ({sl_first_then_tp/total_trades*100:.1f}%) 🎯")
    print(f"3. Pure Wrong Direction (Trend Breakout)       : {pure_wrong} ({pure_wrong/total_trades*100:.1f}%)")
    print(f"4. Chop / Timeouts                             : {timeouts} ({timeouts/total_trades*100:.1f}%)")
    print("-" * 80)
    print(f"🔥 TOTAL TIMES MODEL DIRECTION WAS CORRECT     : {total_right_direction} out of {total_trades} ({total_right_direction/total_trades*100:.1f}%)!")
    print(f"❌ Stop Hunt Loss Fraction of all losses       : {sl_first_then_tp / (sl_first_then_tp + pure_wrong) * 100:.1f}% of all stopped trades!")
    print("=" * 80)

    # Save Markdown Report
    report_file = os.path.join(os.path.dirname(__file__), "full_year_2024_stop_hunt_report.md")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("# 🔬 Full 1-Year (2024) Stop-Hunt vs Direction Accuracy Report\n\n")
        f.write(f"> **Period:** 2024-01-02 to 2024-12-30 (Full 1 Year) | **Asset:** Gold (XAUUSD)\n")
        f.write(f"> **Setup:** 5-Minute Entry + 15-Minute Context | **Total Trades:** {total_trades}\n\n")
        
        f.write("## 1. Overall Full-Year Summary\n\n")
        f.write("| Category | Trade Count | Percentage | Description |\n")
        f.write("| :--- | :--- | :--- | :--- |\n")
        f.write(f"| **Direct Clean Wins** | **{direct_wins}** | **{direct_wins/total_trades*100:.1f}%** | Target hit cleanly without touching SL |\n")
        f.write(f"| **STOP HUNTED (Direction Right, SL Failed)** | **{sl_first_then_tp}** | **{sl_first_then_tp/total_trades*100:.1f}%** | **Pehle SL touch hua, fir price target tak gaya** |\n")
        f.write(f"| **Pure Wrong Direction** | **{pure_wrong}** | **{pure_wrong/total_trades*100:.1f}%** | Breakout continue hua, reversal nahi aaya |\n")
        f.write(f"| **Chop / Timeout** | **{timeouts}** | **{timeouts/total_trades*100:.1f}%** | Na SL hua na TP hua |\n")
        f.write(f"| **TOTAL ACCURATE DIRECTION** | **{total_right_direction}** | **{total_right_direction/total_trades*100:.1f}%** | **Model ne direction right predict ki** |\n\n")

        f.write("## 2. Month-By-Month Breakdown (Jan to Dec 2024)\n\n")
        f.write("| Month | Total Trades | Clean Wins | Stop-Hunted (Right Dir, SL Hit) | Pure Wrong | Direction Accuracy % |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for m, s in sorted(monthly_stats.items()):
            m_dir_acc = (s["direct_wins"] + s["sl_first_then_tp"]) / s["total"] * 100 if s["total"] > 0 else 0.0
            f.write(f"| **{m}** | {s['total']} | {s['direct_wins']} | **{s['sl_first_then_tp']}** | {s['pure_wrong']} | **{m_dir_acc:.1f}%** |\n")

    print(f"\n📄 Saved full 1-year report to: {report_file}")

if __name__ == "__main__":
    run_full_year_analysis()
