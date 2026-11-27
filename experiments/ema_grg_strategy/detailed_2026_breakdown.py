import os
import pandas as pd
import numpy as np

def analyze_2026_detailed():
    csv_path = os.path.join(os.path.dirname(__file__), "grg_rgr_trades_2026.csv")
    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['month'] = df['timestamp'].dt.strftime('%B %Y')

    print("=================================================================")
    print("DETAILED PERFORMANCE REPORT: 2026 DATA (SEP - NOV 2026)")
    print("=================================================================")
    print(f"Date Range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Total GRG / RGR Signals Detected: {len(df)}")

    # Let's inspect across:
    # 1. All Setups (Raw)
    # 2. Top 10% ML Quality Setups (High Conviction)
    # 3. Top 5% ML Quality Setups (Supreme Conviction)

    cutoff_10 = df['pred_prob'].quantile(0.90)
    cutoff_5 = df['pred_prob'].quantile(0.95)

    df_10 = df[df['pred_prob'] >= cutoff_10].copy()
    df_5 = df[df['pred_prob'] >= cutoff_5].copy()

    def generate_metrics(sub_df, name, risk_amt_100=5.0, risk_amt_1k=20.0):
        print(f"\n-------------------------------------------------------------")
        print(f"TIER: {name}")
        print(f"-------------------------------------------------------------")
        tot = len(sub_df)
        wins = (sub_df['outcome'] == 1).sum()
        losses = tot - wins
        wr = (wins / tot) * 100 if tot > 0 else 0
        pf = (wins * 1.5) / (losses * 1.0) if losses > 0 else 0

        # Month by Month
        print(f"Total Trades: {tot} | Wins: {wins} | Losses: {losses} | Win Rate: {wr:.1f}% | Profit Factor: {pf:.2f}")
        print(f"\nMonth-by-Month Breakdown:")
        print(f"{'Month':<15} | {'Trades':>6} | {'Wins':>5} | {'Losses':>6} | {'Win Rate':>8} | {'Net PnL ($100 @ 5%)':>20} | {'Net PnL ($1000 @ $20)':>22}")
        print("-" * 90)

        for m, grp in sub_df.groupby('month', sort=False):
            m_tot = len(grp)
            m_w = (grp['outcome'] == 1).sum()
            m_l = m_tot - m_w
            m_wr = (m_w / m_tot) * 100 if m_tot > 0 else 0
            m_pnl_100 = (m_w * risk_amt_100 * 1.5) - (m_l * risk_amt_100)
            m_pnl_1k = (m_w * risk_amt_1k * 1.5) - (m_l * risk_amt_1k)
            print(f"{m:<15} | {m_tot:>6d} | {m_w:>5d} | {m_l:>6d} | {m_wr:>7.1f}% | {m_pnl_100:>+18.2f}$ | {m_pnl_1k:>+20.2f}$")

        # Capital Simulation
        def sim(bal_start, risk):
            bal = float(bal_start)
            peak = float(bal_start)
            max_dd = 0.0
            for _, r in sub_df.iterrows():
                pnl = (risk * 1.5) if r['outcome'] == 1 else -risk
                bal += pnl
                if bal > peak:
                    peak = bal
                dd = peak - bal
                if dd > max_dd:
                    max_dd = dd
            return bal, (bal - bal_start), max_dd, (max_dd/peak)*100

        b100, ret100, dd100, dd_pct100 = sim(100.0, risk_amt_100)
        b1k, ret1k, dd1k, dd_pct1k = sim(1000.0, risk_amt_1k)

        print(f"\nFinal Capital Account Summary:")
        print(f"  * $100 Account (5% Risk / $5 per trade):")
        print(f"      - Final Balance : ${b100:.2f} (Net Return: {ret100:+.2f}$ or {ret100:+.1f}%)")
        print(f"      - Max Drawdown  : ${dd100:.2f} ({dd_pct100:.1f}%)")
        print(f"  * $1,000 Account (2% Risk / $20 per trade):")
        print(f"      - Final Balance : ${b1k:.2f} (Net Return: {ret1k:+.2f}$ or {ret1k/10:+.1f}%)")
        print(f"      - Max Drawdown  : ${dd1k:.2f} ({dd_pct1k:.1f}%)")

    generate_metrics(df_10, "TOP 10% ML QUALITY SETUPS")
    generate_metrics(df_5, "TOP 5% SUPREME QUALITY SETUPS")

    # Sample Trades for TradingView manual check
    print("\n=================================================================")
    print("SAMPLE RECENT TRADES (FOR TRADINGVIEW VERIFICATION)")
    print("=================================================================")
    print(f"{'Timestamp':<20} | {'Type':<6} | {'Entry':>8} | {'Stop Loss':>10} | {'Target (TP)':>11} | {'Outcome':<7} | {'ML Prob':>7}")
    print("-" * 85)
    for _, tr in df_10.tail(8).iterrows():
        res = "WIN ✅" if tr['outcome'] == 1 else "LOSS ❌"
        print(f"{str(tr['timestamp']):<20} | {tr['trade_type']:<6} | {tr['entry']:>8.2f} | {tr['sl']:>10.2f} | {tr['tp']:>11.2f} | {res:<7} | {tr['pred_prob']:>7.3f}")

if __name__ == "__main__":
    analyze_2026_detailed()
