import os
import sys
import pandas as pd
import numpy as np
import joblib

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.abspath("."))

from src.labeling.event_detector import ObjectiveEventLabeler
from src.features.pre_event_features import PreEventFeatureExtractor

df_1h = pd.read_csv("data/raw_2026/XAUUSD_2026_1h.csv", index_col=0, parse_dates=True)
saved_1h = joblib.load("experiments/production_5yr_to_2026/model_dynamic_1h_5yr.joblib")
clf_1h = saved_1h["clf"]
sl_reg_1h = saved_1h["sl"]
tp_reg_1h = saved_1h["tp"]
feature_cols = saved_1h["cols"]

labeler = ObjectiveEventLabeler(swing_lookback=20, forward_horizon=12, min_atr_expansion=1.0)
events = labeler.detect_and_label_events(df_1h)
feats = PreEventFeatureExtractor().extract_features(df_1h)
merged = events.join(feats[feature_cols], how="inner").dropna(subset=feature_cols)
decisive = merged[merged["outcome_label"].isin([1, 2])].copy()

decisive["p"] = clf_1h.predict_proba(decisive[feature_cols].values)[:, 1]
decisive["pred_sl"] = sl_reg_1h.predict(decisive[feature_cols])
decisive["pred_tp"] = tp_reg_1h.predict(decisive[feature_cols])

signals_1h = decisive[decisive["p"] >= 0.58].copy().sort_index()

def test_survival(signals_df, mode="fixed_old"):
    balance = 100.0
    peak = 100.0
    max_dd = 0.0
    blown = False
    blown_trade = -1
    blown_date = None
    
    trade_num = 0
    consecutive_losses = 0
    max_consec_losses = 0
    wins = 0
    losses = 0
    
    balance_history = [100.0]
    
    for idx, r in signals_df.iterrows():
        if balance < 10.0:
            if not blown:
                blown = True
                blown_trade = trade_num
                blown_date = str(idx)[:16]
            break
            
        trade_num += 1
        direction = r["event_direction"]
        breach = r["breach_price"]
        entry = df_1h.loc[idx, "close"]
        atr = r["atr"]
        
        if mode == "fixed_old":
            if direction == "UPSIDE":
                sl = breach + 0.2 * atr
                risk_pts = max(sl - entry, 1.0)
                tp = entry - (risk_pts * 2.0)
            else:
                sl = breach - 0.2 * atr
                risk_pts = max(entry - sl, 1.0)
                tp = entry + (risk_pts * 2.0)
            win_payout = 19.50 # 1:2 RR ($20 - $0.50 spread)
            loss_cost = 10.50  # -$10 - $0.50 spread
        else: # AI Dynamic
            sl_dist = max(r["pred_sl"], 1.0 * atr)
            tp_dist = max(r["pred_tp"], sl_dist * 1.5)
            if direction == "UPSIDE":
                sl = entry + sl_dist
                tp = entry - tp_dist
            else:
                sl = entry - sl_dist
                tp = entry + tp_dist
            win_payout = 14.50 # 1:1.5 RR ($15 - $0.50 spread)
            loss_cost = 10.50
            
        pos = df_1h.index.get_loc(idx)
        fwd = df_1h.iloc[pos+1 : pos+13]
        
        is_win = False
        is_loss = False
        
        for i, (_, f_row) in enumerate(fwd.iterrows()):
            h, l = f_row["high"], f_row["low"]
            if direction == "UPSIDE":
                if h >= sl:
                    is_loss = True
                    break
                elif l <= tp:
                    is_win = True
                    break
            else:
                if l <= sl:
                    is_loss = True
                    break
                elif h >= tp:
                    is_win = True
                    break
                    
        if is_win:
            balance += win_payout
            wins += 1
            consecutive_losses = 0
        elif is_loss:
            balance -= loss_cost
            losses += 1
            consecutive_losses += 1
            if consecutive_losses > max_consec_losses:
                max_consec_losses = consecutive_losses
        else:
            balance -= 0.50 # spread
            
        if balance > peak:
            peak = balance
        dd = (peak - balance) / peak * 100.0
        if dd > max_dd:
            max_dd = dd
        balance_history.append(balance)
        
    return {
        "blown": blown,
        "blown_trade": blown_trade,
        "blown_date": blown_date,
        "final_balance": balance,
        "peak": peak,
        "max_dd": max_dd,
        "wins": wins,
        "losses": losses,
        "max_consec_losses": max_consec_losses,
        "total_executed": trade_num
    }

print("=== 2026 REAL TRUTH SURVIVAL TEST ($100 START, $10 RISK) ===")
res_fixed = test_survival(signals_1h, mode="fixed_old")
print(f"Old Fixed SL (0.2 ATR) -> Blown: {res_fixed['blown']}, Date: {res_fixed['blown_date']}, Trade: {res_fixed['blown_trade']}, Max Losses in a Row: {res_fixed['max_consec_losses']}, Final: {res_fixed['final_balance']:.2f} USD")

res_dynamic = test_survival(signals_1h, mode="ai_dynamic")
print(f"New AI Dynamic SL     -> Blown: {res_dynamic['blown']}, Date: {res_dynamic['blown_date']}, Trade: {res_dynamic['blown_trade']}, Max Losses in a Row: {res_dynamic['max_consec_losses']}, Final: {res_dynamic['final_balance']:.2f} USD")
