"""
Run the Gold Market Behaviour Research Engine on 5-Year Data (2021-2025)
"""

import sys
import os

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.research.engine import GoldMarketResearchEngine

def main():
    print("==================================================================")
    print("🚀 LAUNCHING GOLD MARKET BEHAVIOUR QUANTITATIVE RESEARCH ENGINE")
    print("   Asset: Gold (XAUUSD)")
    print("   Period: 2021 - 2025 (Full 5 Years)")
    print("   Timeframes: 15M (Execution) synchronized with 1H (Context)")
    print("==================================================================")
    
    engine = GoldMarketResearchEngine(
        ltf="15m",
        htf="1h",
        swing_lookback=24,
        forward_horizon=16,
        min_atr_expansion=1.0
    )
    
    events_df, summary = engine.run_full_discovery()
    
    print("\n" + "=" * 66)
    print("🎯 RESEARCH ENGINE EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 66)
    print(f"Total Level Breaches Evaluated: {summary['total_events']:,}")
    print(f"Empirical Sweeps (Reversals)   : {summary['sweeps']:,}")
    print(f"Empirical Runs (Continuations) : {summary['runs']:,}")
    print(f"Statistically Significant Pre-Conditions: {len(summary['significant_features'])} features")
    print("\nCheck full report at: d:\\Liquidity-Bot\\reports\\gold_market_behaviour_research_report.md")

if __name__ == "__main__":
    main()
