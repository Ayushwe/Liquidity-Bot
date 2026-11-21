"""
Multi-Timeframe Data Loader & Point-in-Time Synchronizer
Adheres to strict zero-lookahead anti-leakage contracts.
"""

import os
import pandas as pd
from typing import Dict, List, Optional, Union
from datetime import timedelta

TIMEFRAME_DURATIONS = {
    "1m": pd.Timedelta(minutes=1),
    "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
}

class MultiTimeframeDataLoader:
    """
    Loads multi-timeframe OHLCV data and synchronizes higher timeframe
    features onto lower timeframe bars with strict point-in-time safety.
    """
    
    def __init__(
        self,
        data_dir: Optional[str] = None,
        in_memory_dfs: Optional[Dict[str, pd.DataFrame]] = None
    ):
        self.data_dir = data_dir or r"d:\Liquidity-Bot\data\raw"
        self.dfs: Dict[str, pd.DataFrame] = {}
        
        if in_memory_dfs:
            for tf, df in in_memory_dfs.items():
                self.dfs[tf.lower()] = df.copy()
        
    def load_timeframe(
        self,
        tf: str,
        filename: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """Load a single timeframe CSV from disk if not already loaded."""
        tf = tf.lower()
        if tf in self.dfs and filename is None:
            df = self.dfs[tf]
        else:
            if filename is None:
                filename = f"XAUUSD_5Y_{tf}.csv"
            filepath = os.path.join(self.data_dir, filename)
            if not os.path.exists(filepath):
                raise FileNotFoundError(f"Data file not found: {filepath}")
                
            df = pd.read_csv(filepath, parse_dates=["Datetime"], index_col="Datetime")
            df = df.sort_index()
            self.dfs[tf] = df
            
        if start_date:
            df = df.loc[df.index >= pd.to_datetime(start_date)]
        if end_date:
            df = df.loc[df.index <= pd.to_datetime(end_date)]
            
        return df

    def get_latest_completed_htf(self, query_time: pd.Timestamp, htf: str) -> Optional[pd.Series]:
        """
        Retrieves the latest completed HTF candle as of query_time.
        Candle timestamp is the START of the bar, so it completes at (start + duration).
        """
        htf = htf.lower()
        if htf not in self.dfs:
            self.load_timeframe(htf)
            
        df_htf = self.dfs[htf]
        duration = TIMEFRAME_DURATIONS.get(htf)
        if duration is None:
            raise ValueError(f"Unknown timeframe duration for: {htf}")
            
        # A bar is completed if its completion time <= query_time
        # i.e., bar_start <= query_time - duration
        max_valid_start = query_time - duration
        
        # Binary search for valid candles
        idx = df_htf.index.searchsorted(max_valid_start, side='right') - 1
        if idx >= 0:
            return df_htf.iloc[idx]
        return None

    def align_htf_onto_ltf(
        self,
        ltf: str,
        htf: str,
        htf_cols: Optional[List[str]] = None,
        prefix: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Vectorized alignment of HTF features onto an LTF dataframe using merge_asof.
        Guarantees zero-lookahead bias.
        """
        ltf = ltf.lower()
        htf = htf.lower()
        
        if ltf not in self.dfs:
            self.load_timeframe(ltf)
        if htf not in self.dfs:
            self.load_timeframe(htf)
            
        df_ltf = self.dfs[ltf].copy()
        df_htf = self.dfs[htf].copy()
        
        duration = TIMEFRAME_DURATIONS[htf]
        if htf_cols is None:
            htf_cols = ["open", "high", "low", "close", "volume"]
            
        # HTF becomes available at bar_start + duration
        df_htf_avail = df_htf[htf_cols].copy()
        df_htf_avail.index = df_htf_avail.index + duration
        
        col_prefix = prefix or f"htf_{htf}_"
        rename_map = {col: f"{col_prefix}{col}" for col in htf_cols}
        df_htf_avail = df_htf_avail.rename(columns=rename_map)
        
        # Reset index for merge_asof
        df_ltf_reset = df_ltf.reset_index()
        df_htf_reset = df_htf_avail.reset_index()
        
        merged = pd.merge_asof(
            df_ltf_reset,
            df_htf_reset,
            on="Datetime",
            direction="backward"
        )
        
        merged = merged.set_index("Datetime")
        return merged
