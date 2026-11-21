"""
Interactive Real-Time Inference Demo
Given current Gold market candles across timeframes (1H + 15M/5M),
evaluates whether an active level breach is developing, extracts pre-event features,
and outputs calibrated probabilities: P(Sweep), P(Run), and Confidence.
"""

import sys
import os
import pandas as pd
import numpy as np

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.models.predictor import LiquidityPredictiveModel
from src.features.pre_event_features import PreEventFeatureExtractor
from src.data.loader import MultiTimeframeDataLoader

def run_inference_demo():
    print("==================================================================")
    print("🔮 LIQUIDITY MODEL INFERENCE ENGINE DEMO")
    print("   Asset: Gold (XAUUSD)")
    print("==================================================================")
    
    loader = MultiTimeframeDataLoader()
    df_15m = loader.load_timeframe("15m")
    df_1h = loader.load_timeframe("1h")
    
    # Take the latest 100 candles of 15M
    recent_15m = df_15m.iloc[-100:].copy()
    
    # Synchronize HTF without lookahead
    synced = loader.align_htf_onto_ltf("15m", "1h", htf_cols=["close", "volume"])
    recent_synced = synced.loc[recent_15m.index].copy()
    
    # Extract features
    extractor = PreEventFeatureExtractor()
    feat_df = extractor.extract_features(recent_synced)
    
    # Load trained model
    model = LiquidityPredictiveModel()
    
    # Predict on the last 5 bars
    last_5 = feat_df.iloc[-5:]
    preds = model.predict_probabilities(last_5)
    
    print("\n📊 Recent Market Evaluation (Last 5 Bars):")
    print("-" * 75)
    for ts, row in preds.iterrows():
        close_p = recent_15m.loc[ts, "close"]
        high_p = recent_15m.loc[ts, "high"]
        low_p = recent_15m.loc[ts, "low"]
        print(f"Time: {str(ts)[:16]} | Price: {close_p:.2f} (H:{high_p:.2f}, L:{low_p:.2f})")
        print(f"  -> Regime: {row['predicted_regime']:5s} | P(Sweep): {row['p_sweep']*100:5.1f}% | P(Run): {row['p_run']*100:5.1f}% | Confidence: {row['confidence']*100:4.1f}%\n")

if __name__ == "__main__":
    run_inference_demo()
