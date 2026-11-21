"""
XAUUSD Historical Data Downloader
=================================
Downloads Gold price data for multiple timeframes: Daily, 4H, 1H, 15M, 5M
Period: 2021-01-01 to 2025-12-31 (previous 5 years)

Data Source: Yahoo Finance (Gold Futures GC=F)

Notes:
- yfinance limits: Daily (unlimited), 1H (~730 days), 15M/5M (~60 days)
- For 1H we chunk requests to maximize coverage
- 4H is resampled from 1H data
- 15M and 5M have limited history from yfinance
"""

import yfinance as yf
import pandas as pd
import numpy as np
import os
import time
import json
from datetime import datetime, timedelta

# =============================================================================
# CONFIG
# =============================================================================
SYMBOL = "GC=F"           # Gold Futures (best liquidity & data availability)
START_DATE = "2021-01-01"
END_DATE = "2025-12-31"
DATA_DIR = r"d:\Liquidity-Bot\data\raw"

os.makedirs(DATA_DIR, exist_ok=True)

# Track results
download_report = {}


def download_daily():
    """Download Daily data - full 5 years available"""
    print("\n" + "=" * 60)
    print("📊 Downloading DAILY data (2021-2025)...")
    print("=" * 60)
    
    try:
        df = yf.download(
            SYMBOL,
            start=START_DATE,
            end=END_DATE,
            interval="1d",
            auto_adjust=True,
            progress=True
        )
        
        if df.empty:
            print("  ❌ No daily data returned")
            download_report["daily"] = {"status": "FAILED", "rows": 0}
            return None
        
        # Flatten multi-level columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        # Clean data
        df = df.dropna(subset=["Close"])
        df.index.name = "Datetime"
        
        filepath = os.path.join(DATA_DIR, "XAUUSD_daily.csv")
        df.to_csv(filepath)
        
        info = {
            "status": "SUCCESS",
            "rows": len(df),
            "start": str(df.index.min()),
            "end": str(df.index.max()),
            "file": filepath,
            "columns": list(df.columns)
        }
        download_report["daily"] = info
        print(f"  ✅ {len(df)} rows | {df.index.min().date()} to {df.index.max().date()}")
        return df
        
    except Exception as e:
        print(f"  ❌ Error: {e}")
        download_report["daily"] = {"status": "ERROR", "error": str(e)}
        return None


def download_hourly():
    """
    Download 1H data - yfinance allows ~730 days per request.
    We chunk the 5-year period into ~2-year windows to maximize data.
    """
    print("\n" + "=" * 60)
    print("📊 Downloading 1H data (chunked for max coverage)...")
    print("=" * 60)
    
    all_data = []
    
    # Create date chunks (730 days each to stay within yfinance limits)
    chunk_starts = []
    current = datetime(2021, 1, 1)
    end = datetime(2025, 12, 31)
    
    while current < end:
        chunk_end = min(current + timedelta(days=729), end)
        chunk_starts.append((current.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))
        current = chunk_end + timedelta(days=1)
    
    for i, (cs, ce) in enumerate(chunk_starts):
        print(f"  Chunk {i+1}/{len(chunk_starts)}: {cs} to {ce}...")
        try:
            df_chunk = yf.download(
                SYMBOL,
                start=cs,
                end=ce,
                interval="1h",
                auto_adjust=True,
                progress=False
            )
            
            if not df_chunk.empty:
                # Flatten multi-level columns if present
                if isinstance(df_chunk.columns, pd.MultiIndex):
                    df_chunk.columns = df_chunk.columns.get_level_values(0)
                all_data.append(df_chunk)
                print(f"    ✅ {len(df_chunk)} rows")
            else:
                print(f"    ⚠️ No data for this chunk (may be beyond yfinance limit)")
            
            time.sleep(1)  # Rate limiting
            
        except Exception as e:
            print(f"    ❌ Error: {e}")
            time.sleep(2)
    
    if all_data:
        df = pd.concat(all_data)
        df = df[~df.index.duplicated(keep='first')]
        df = df.sort_index()
        df = df.dropna(subset=["Close"])
        df.index.name = "Datetime"
        
        filepath = os.path.join(DATA_DIR, "XAUUSD_1h.csv")
        df.to_csv(filepath)
        
        info = {
            "status": "SUCCESS",
            "rows": len(df),
            "start": str(df.index.min()),
            "end": str(df.index.max()),
            "file": filepath
        }
        download_report["1h"] = info
        print(f"\n  ✅ Total 1H: {len(df)} rows | {df.index.min()} to {df.index.max()}")
        return df
    else:
        print("  ❌ No 1H data available")
        download_report["1h"] = {"status": "FAILED", "rows": 0}
        return None


def resample_to_4h(df_1h):
    """Generate 4H data by resampling 1H data"""
    print("\n" + "=" * 60)
    print("📊 Generating 4H data (resampled from 1H)...")
    print("=" * 60)
    
    if df_1h is None or df_1h.empty:
        print("  ❌ No 1H data to resample")
        download_report["4h"] = {"status": "FAILED", "rows": 0, "note": "No 1H data available"}
        return None
    
    try:
        df_4h = df_1h.resample("4h").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        }).dropna()
        
        df_4h.index.name = "Datetime"
        filepath = os.path.join(DATA_DIR, "XAUUSD_4h.csv")
        df_4h.to_csv(filepath)
        
        info = {
            "status": "SUCCESS",
            "rows": len(df_4h),
            "start": str(df_4h.index.min()),
            "end": str(df_4h.index.max()),
            "file": filepath,
            "note": "Resampled from 1H data"
        }
        download_report["4h"] = info
        print(f"  ✅ {len(df_4h)} rows | {df_4h.index.min()} to {df_4h.index.max()}")
        return df_4h
        
    except Exception as e:
        print(f"  ❌ Error: {e}")
        download_report["4h"] = {"status": "ERROR", "error": str(e)}
        return None


def download_15m():
    """Download 15M data - limited to ~60 days on yfinance"""
    print("\n" + "=" * 60)
    print("📊 Downloading 15M data (yfinance limit: ~60 days)...")
    print("=" * 60)
    
    try:
        df = yf.download(
            SYMBOL,
            period="60d",
            interval="15m",
            auto_adjust=True,
            progress=True
        )
        
        if df.empty:
            print("  ❌ No 15M data returned")
            download_report["15m"] = {"status": "FAILED", "rows": 0}
            return None
        
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        df = df.dropna(subset=["Close"])
        df.index.name = "Datetime"
        
        filepath = os.path.join(DATA_DIR, "XAUUSD_15m.csv")
        df.to_csv(filepath)
        
        info = {
            "status": "SUCCESS",
            "rows": len(df),
            "start": str(df.index.min()),
            "end": str(df.index.max()),
            "file": filepath,
            "note": "yfinance limited to ~60 days history"
        }
        download_report["15m"] = info
        print(f"  ✅ {len(df)} rows | {df.index.min()} to {df.index.max()}")
        return df
        
    except Exception as e:
        print(f"  ❌ Error: {e}")
        download_report["15m"] = {"status": "ERROR", "error": str(e)}
        return None


def download_5m():
    """Download 5M data - limited to ~60 days on yfinance"""
    print("\n" + "=" * 60)
    print("📊 Downloading 5M data (yfinance limit: ~60 days)...")
    print("=" * 60)
    
    try:
        df = yf.download(
            SYMBOL,
            period="60d",
            interval="5m",
            auto_adjust=True,
            progress=True
        )
        
        if df.empty:
            print("  ❌ No 5M data returned")
            download_report["5m"] = {"status": "FAILED", "rows": 0}
            return None
        
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        df = df.dropna(subset=["Close"])
        df.index.name = "Datetime"
        
        filepath = os.path.join(DATA_DIR, "XAUUSD_5m.csv")
        df.to_csv(filepath)
        
        info = {
            "status": "SUCCESS",
            "rows": len(df),
            "start": str(df.index.min()),
            "end": str(df.index.max()),
            "file": filepath,
            "note": "yfinance limited to ~60 days history"
        }
        download_report["5m"] = info
        print(f"  ✅ {len(df)} rows | {df.index.min()} to {df.index.max()}")
        return df
        
    except Exception as e:
        print(f"  ❌ Error: {e}")
        download_report["5m"] = {"status": "ERROR", "error": str(e)}
        return None


def download_1m():
    """Download 1M data - very limited on yfinance (~7 days)"""
    print("\n" + "=" * 60)
    print("📊 Downloading 1M data (yfinance limit: ~7 days)...")
    print("=" * 60)
    
    try:
        df = yf.download(
            SYMBOL,
            period="7d",
            interval="1m",
            auto_adjust=True,
            progress=True
        )
        
        if df.empty:
            print("  ❌ No 1M data returned")
            download_report["1m"] = {"status": "FAILED", "rows": 0}
            return None
        
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        df = df.dropna(subset=["Close"])
        df.index.name = "Datetime"
        
        filepath = os.path.join(DATA_DIR, "XAUUSD_1m.csv")
        df.to_csv(filepath)
        
        info = {
            "status": "SUCCESS",
            "rows": len(df),
            "start": str(df.index.min()),
            "end": str(df.index.max()),
            "file": filepath,
            "note": "yfinance limited to ~7 days history"
        }
        download_report["1m"] = info
        print(f"  ✅ {len(df)} rows | {df.index.min()} to {df.index.max()}")
        return df
        
    except Exception as e:
        print(f"  ❌ Error: {e}")
        download_report["1m"] = {"status": "ERROR", "error": str(e)}
        return None


def download_dxy_daily():
    """Download DXY (Dollar Index) daily data for correlation analysis"""
    print("\n" + "=" * 60)
    print("📊 Downloading DXY Daily data (for correlation)...")
    print("=" * 60)
    
    try:
        df = yf.download(
            "DX-Y.NYB",
            start=START_DATE,
            end=END_DATE,
            interval="1d",
            auto_adjust=True,
            progress=True
        )
        
        if df.empty:
            print("  ❌ No DXY data returned")
            download_report["dxy_daily"] = {"status": "FAILED", "rows": 0}
            return None
        
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        df = df.dropna(subset=["Close"])
        df.index.name = "Datetime"
        
        filepath = os.path.join(DATA_DIR, "DXY_daily.csv")
        df.to_csv(filepath)
        
        info = {
            "status": "SUCCESS",
            "rows": len(df),
            "start": str(df.index.min()),
            "end": str(df.index.max()),
            "file": filepath
        }
        download_report["dxy_daily"] = info
        print(f"  ✅ {len(df)} rows | {df.index.min().date()} to {df.index.max().date()}")
        return df
        
    except Exception as e:
        print(f"  ❌ Error: {e}")
        download_report["dxy_daily"] = {"status": "ERROR", "error": str(e)}
        return None


def print_summary():
    """Print download summary"""
    print("\n")
    print("=" * 60)
    print("📋 DOWNLOAD SUMMARY - XAUUSD Historical Data")
    print("=" * 60)
    
    total_rows = 0
    for tf in ["daily", "4h", "1h", "15m", "5m", "1m", "dxy_daily"]:
        info = download_report.get(tf, {})
        status = info.get("status", "NOT RUN")
        rows = info.get("rows", 0)
        start = info.get("start", "N/A")
        end = info.get("end", "N/A")
        note = info.get("note", "")
        
        icon = "✅" if status == "SUCCESS" else "❌"
        total_rows += rows
        
        label = f"DXY Daily" if tf == "dxy_daily" else f"XAUUSD {tf.upper()}"
        print(f"  {icon} {label:15s} | {rows:>8,} rows | {start[:10] if start != 'N/A' else 'N/A':>12s} to {end[:10] if end != 'N/A' else 'N/A':>12s} | {note}")
    
    print(f"\n  📦 Total data points: {total_rows:,}")
    print(f"  📁 Data directory: {DATA_DIR}")
    
    # Save report
    report_path = os.path.join(DATA_DIR, "_download_report.json")
    with open(report_path, "w") as f:
        json.dump(download_report, f, indent=2, default=str)
    print(f"  📄 Report saved: {report_path}")
    
    # Print warnings about limited data
    limited = []
    for tf in ["15m", "5m", "1m"]:
        info = download_report.get(tf, {})
        if info.get("status") == "SUCCESS" and info.get("rows", 0) > 0:
            limited.append(tf)
    
    if limited:
        print(f"\n  ⚠️  WARNING: {', '.join(limited)} data is limited (yfinance restriction).")
        print(f"     For full 5-year intraday data, consider:")
        print(f"     1. MetaTrader 5 (MT5) - Free with demo account")
        print(f"     2. Dukascopy historical data (free tick data)")
        print(f"     3. Twelve Data API (free tier: 800 credits/day)")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    print("🚀 XAUUSD Historical Data Download")
    print(f"   Period: {START_DATE} to {END_DATE}")
    print(f"   Source: Yahoo Finance ({SYMBOL})")
    print(f"   Output: {DATA_DIR}")
    
    # Download all timeframes
    df_daily = download_daily()
    df_1h = download_hourly()
    df_4h = resample_to_4h(df_1h)
    df_15m = download_15m()
    df_5m = download_5m()
    df_1m = download_1m()
    df_dxy = download_dxy_daily()
    
    # Print summary
    print_summary()
    
    print("\n✅ Data download complete!")
