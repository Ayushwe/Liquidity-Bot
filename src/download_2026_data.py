"""
Download Current Year (2026) Data for Gold (XAUUSD)
Period: 2026-01-01 to 2026-11-20 (Today)
Timeframes: 1D, 4H, 1H, 15M, 5M
"""

import os
import sys
import yfinance as yf
import pandas as pd

sys.stdout.reconfigure(line_buffering=True)

DATA_DIR = r"d:\Liquidity-Bot\data\raw_2026"
os.makedirs(DATA_DIR, exist_ok=True)

SYMBOL = "GC=F"

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Close"]).copy()
    # Normalize column names
    df = df.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume"
    })
    df.index.name = "Datetime"
    # Remove timezone for clean processing
    if df.index.tz is not None:
        df.index = df.index.tz_convert(None)
    return df.sort_index()

def main():
    print("==================================================================")
    print("📥 DOWNLOADING 2026 CURRENT YEAR DATA (XAUUSD)")
    print("   Target: 2026-01-01 to Present (Nov 2026)")
    print("==================================================================")
    
    # 1. Daily 2026
    print("1. Downloading 2026 Daily data...")
    df_1d = yf.download(SYMBOL, start="2026-01-01", end="2026-11-21", interval="1d", progress=False)
    df_1d = clean_df(df_1d)
    out_1d = os.path.join(DATA_DIR, "XAUUSD_2026_1d.csv")
    df_1d.to_csv(out_1d)
    print(f"   ✅ 1D: {len(df_1d)} bars | {df_1d.index.min().date()} to {df_1d.index.max().date()}")
    
    # 2. 1H 2026 (Full year)
    print("2. Downloading 2026 1H data (Full Year)...")
    df_1h = yf.download(SYMBOL, start="2026-01-01", end="2026-11-21", interval="1h", progress=False)
    df_1h = clean_df(df_1h)
    out_1h = os.path.join(DATA_DIR, "XAUUSD_2026_1h.csv")
    df_1h.to_csv(out_1h)
    print(f"   ✅ 1H: {len(df_1h)} bars | {df_1h.index.min()} to {df_1h.index.max()}")
    
    # 3. 4H 2026 (Resampled from 1H)
    print("3. Generating 2026 4H data (Resampled from 1H)...")
    df_4h = df_1h.resample("4h").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    }).dropna()
    df_4h.index.name = "Datetime"
    out_4h = os.path.join(DATA_DIR, "XAUUSD_2026_4h.csv")
    df_4h.to_csv(out_4h)
    print(f"   ✅ 4H: {len(df_4h)} bars | {df_4h.index.min()} to {df_4h.index.max()}")
    
    # 4. 15M 2026 (Recent ~60 days up to today)
    print("4. Downloading 2026 15M data...")
    df_15m = yf.download(SYMBOL, period="60d", interval="15m", progress=False)
    df_15m = clean_df(df_15m)
    out_15m = os.path.join(DATA_DIR, "XAUUSD_2026_15m.csv")
    df_15m.to_csv(out_15m)
    print(f"   ✅ 15M: {len(df_15m)} bars | {df_15m.index.min()} to {df_15m.index.max()}")
    
    # 5. 5M 2026 (Recent ~60 days up to today)
    print("5. Downloading 2026 5M data...")
    df_5m = yf.download(SYMBOL, period="60d", interval="5m", progress=False)
    df_5m = clean_df(df_5m)
    out_5m = os.path.join(DATA_DIR, "XAUUSD_2026_5m.csv")
    df_5m.to_csv(out_5m)
    print(f"   ✅ 5M: {len(df_5m)} bars | {df_5m.index.min()} to {df_5m.index.max()}")

    print("\n✅ All 2026 current year data downloaded and saved to: " + DATA_DIR)

if __name__ == "__main__":
    main()
