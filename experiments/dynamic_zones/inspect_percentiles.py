import os
import joblib
import pandas as pd
import numpy as np

def inspect_percentiles():
    base_dir = os.path.dirname(__file__)
    model_path = os.path.join(base_dir, "model_5yr_dynamic_zones.joblib")
    model = joblib.load(model_path)

    # Load 2026 events
    from fast_5yr_zone_pipeline import Fast5YrZonePipeline
    raw_2026_dir = os.path.join(os.path.dirname(os.path.dirname(base_dir)), "data", "raw_2026")
    df_26_5m = pd.read_csv(os.path.join(raw_2026_dir, "XAUUSD_2026_5m.csv"))
    df_26_5m['Datetime'] = pd.to_datetime(df_26_5m['Datetime'])
    df_26_5m = df_26_5m.set_index('Datetime').sort_index()

    df_26_15m = pd.read_csv(os.path.join(raw_2026_dir, "XAUUSD_2026_15m.csv"))
    df_26_15m['Datetime'] = pd.to_datetime(df_26_15m['Datetime'])
    df_26_15m = df_26_15m.set_index('Datetime').sort_index()

    df_26_1h = pd.read_csv(os.path.join(raw_2026_dir, "XAUUSD_2026_1h.csv"))
    df_26_1h['Datetime'] = pd.to_datetime(df_26_1h['Datetime'])
    df_26_1h = df_26_1h.set_index('Datetime').sort_index()

    pipeline = Fast5YrZonePipeline(spread_cost=0.30, risk_reward_ratio=1.2, min_confluence=2)
    events_2026 = pipeline.process_and_extract_events(df_26_5m, df_26_15m, df_26_1h)

    feature_cols = [
        "confluence_count",
        "levels_in_cluster",
        "zone_width_atr",
        "wick_ratio",
        "penetration_atr",
        "vol_ratio",
        "macro_trend"
    ]

    probs = model.predict_proba(events_2026[feature_cols])[:, 1]
    events_2026['prob'] = probs

    print("\n========================================================")
    print("PROBABILITY DISTRIBUTION OF 2026 EVENTS")
    print("========================================================")
    print(f"Min: {probs.min():.4f} | 25%: {np.percentile(probs, 25):.4f} | Median: {np.median(probs):.4f} | 75%: {np.percentile(probs, 75):.4f} | 90%: {np.percentile(probs, 90):.4f} | Max: {probs.max():.4f}")

    print("\n==========================================================================================")
    print("CAPITAL SURVIVAL BY TOP PERCENTILES (STARTING BALANCE $100, 1:1.2 R:R, $0.30 SPREAD)")
    print("==========================================================================================")
    print(f"{'Selection':<20} | {'Trades':>6} | {'Win Rate':>8} | {'PF':>6} | {'Final $ (2% Risk)':>18} | {'Final $ (5% Risk)':>18} | {'Final $ (10% Risk)':>19}")
    print("-" * 105)

    for pct in [100, 75, 50, 30, 20, 10, 5]:
        cutoff = np.percentile(probs, 100 - pct)
        sub = events_2026[events_2026['prob'] >= cutoff].copy()
        n = len(sub)
        if n == 0:
            continue
        wins = (sub['outcome'] == 1).sum()
        losses = (sub['outcome'] == 0).sum()
        wr = (wins / n) * 100
        pf = (wins * 1.2) / (losses * 1.0) if losses > 0 else 0

        def sim(risk):
            bal = 100.0
            peak = 100.0
            max_dd = 0.0
            blown = False
            for _, r in sub.iterrows():
                if bal <= risk:
                    blown = True
                    break
                pnl = (risk * 1.2) if r['outcome'] == 1 else -risk
                bal += pnl
                if bal > peak:
                    peak = bal
                dd = peak - bal
                if dd > max_dd:
                    max_dd = dd
            status = "BLOWN" if blown else f"${bal:.2f}"
            return status

        res_2 = sim(2.0)
        res_5 = sim(5.0)
        res_10 = sim(10.0)

        label = f"Top {pct}% (P>={cutoff:.3f})" if pct < 100 else "All Trades (100%)"
        print(f"{label:<20} | {n:>6d} | {wr:>7.1f}% | {pf:>6.2f} | {res_2:>18} | {res_5:>18} | {res_10:>19}")

if __name__ == "__main__":
    inspect_percentiles()
