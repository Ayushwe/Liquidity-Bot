"""
High-Speed 5-Year XAUUSD Multi-Timeframe Data Fetcher (2021 - 2025)
Source: Hugging Face (ZombitX64/xauusd-gold-price-historical-data-2004-2025)
Optimized with instant byte-level filtering & vectorized datetime conversion.
"""

import os
import sys
import json
import urllib.request
import pandas as pd
import time

sys.stdout.reconfigure(line_buffering=True)

OUTPUT_DIR = r"d:\Liquidity-Bot\data\raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)

START_PREFIX = "2021.01.01"
END_PREFIX = "2025.12.31"

BASE_URL = "https://huggingface.co/datasets/ZombitX64/xauusd-gold-price-historical-data-2004-2025/resolve/main/"

FILES_MAP = {
    "1d": ("XAU_1d_data.jsonl", "XAUUSD_5Y_1d.csv"),
    "4h": ("XAU_4h_data.jsonl", "XAUUSD_5Y_4h.csv"),
    "1h": ("XAU_1h_data.jsonl", "XAUUSD_5Y_1h.csv"),
    "15m": ("XAU_15m_data.jsonl", "XAUUSD_5Y_15m.csv"),
    "5m": ("XAU_5m_data.jsonl", "XAUUSD_5Y_5m.csv"),
    "1m": ("XAU_1m_data.jsonl", "XAUUSD_5Y_1m.csv"),
}

def process_timeframe(tf, remote_file, out_file):
    print(f"\n==========================================")
    print(f"📥 Processing Timeframe: {tf.upper()} ({remote_file})")
    print(f"==========================================")
    
    url = BASE_URL + remote_file
    out_path = os.path.join(OUTPUT_DIR, out_file)
    
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    
    t0 = time.time()
    rows = []
    line_count = 0
    in_range = 0
    
    try:
        with urllib.request.urlopen(req) as response:
            for line in response:
                line_count += 1
                if b'"Date":"' in line:
                    idx = line.find(b'"Date":"') + 8
                    d_prefix = line[idx:idx+10].decode('ascii', errors='ignore')
                    
                    if START_PREFIX <= d_prefix <= END_PREFIX:
                        record = json.loads(line.decode('utf-8'))
                        rows.append(record)
                        in_range += 1
                
                if line_count % 500000 == 0:
                    print(f"   Read {line_count:,} lines... ({in_range:,} bars in 2021-2025)")

        elapsed = time.time() - t0
        print(f"   Finished streaming in {elapsed:.1f}s | Total lines: {line_count:,} | 2021-2025: {in_range:,}")

        if rows:
            print("   Converting to DataFrame & parsing timestamps...")
            df = pd.DataFrame(rows)
            df["Datetime"] = pd.to_datetime(df["Date"].str.replace('.', '-', regex=False))
            df = df.drop(columns=["Date"]).set_index("Datetime").sort_index()
            
            df = df.rename(columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume"
            })
            
            df.to_csv(out_path)
            size_mb = os.path.getsize(out_path) / (1024 * 1024)
            print(f"✅ Saved: {out_file} ({size_mb:.2f} MB)")
            print(f"   Start: {df.index.min()} | End: {df.index.max()} | Count: {len(df):,}")
            return len(df)
        else:
            print(f"⚠️ No bars found for {tf}")
            return 0

    except Exception as e:
        print(f"❌ Error on {tf}: {e}")
        return 0

def main():
    target_tfs = sys.argv[1:] if len(sys.argv) > 1 else ["1d", "4h", "1h", "15m", "5m"]
    summary = {}
    
    start_all = time.time()
    for tf in target_tfs:
        if tf in FILES_MAP:
            remote_file, out_file = FILES_MAP[tf]
            bars = process_timeframe(tf, remote_file, out_file)
            summary[tf] = bars
        else:
            print(f"Unknown timeframe: {tf}")
            
    total_time = time.time() - start_all
    print("\n" + "=" * 55)
    print(f"🎯 DOWNLOAD & FILTER SUMMARY (2021 - 2025) [Took {total_time:.1f}s]")
    print("=" * 55)
    for tf, count in summary.items():
        print(f"  {tf.upper():5s} : {count:>8,} candles")

if __name__ == "__main__":
    main()
