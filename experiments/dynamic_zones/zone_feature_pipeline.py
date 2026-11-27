import os
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from candidate_zone_extractor import CandidateZoneExtractor

class ZoneFeatureAndLabelPipeline:
    """
    Step 2 & Step 3:
    1. Detects Zone Interaction events (price enters or pierces a dynamic zone).
    2. Computes rich structural and quality features per event (confluence, age, touches, wick ratio, ATR-normalized penetration).
    3. Triple-Barrier sequential outcome labeling with spread/slippage costs ($0.30) and time barrier.
    4. Purges overlapping samples to eliminate cross-correlation leakage.
    """

    def __init__(
        self,
        spread_cost: float = 0.30,         # $0.30/oz spread + slippage
        profit_target_atr: float = 1.5,    # 1.5x ATR target (balanced for realistic execution)
        time_barrier_bars: int = 24,       # 24 5M bars (2 hours) max holding
        min_confluence: int = 1            # Soft filter: at least 1 confirmed level (confluence passed as feature)
    ):
        self.spread_cost = spread_cost
        self.profit_target_atr = profit_target_atr
        self.time_barrier_bars = time_barrier_bars
        self.min_confluence = min_confluence
        self.extractor = CandidateZoneExtractor()

    def process_dataset(
        self,
        df_5m: pd.DataFrame,
        df_15m: pd.DataFrame,
        df_h1: pd.DataFrame
    ) -> pd.DataFrame:
        print("[1/4] Calculating technical base indicators (ATR, EMA, Vol SMA)...")
        atr_5m = self.extractor.calculate_atr(df_5m)
        vol_sma_5m = df_5m['volume'].rolling(20, min_periods=1).mean()
        
        # H1 Trend filter feature (50 EMA on H1 interpolated to 5M)
        ema50_h1 = df_h1['close'].ewm(span=50, adjust=False).mean()
        h1_trend_5m = ema50_h1.reindex(df_5m.index, method='ffill')
        macro_trend_dir = np.where(df_5m['close'] > h1_trend_5m, 1, -1)

        print("[2/4] Extracting candidate levels pool (Pivots + Session + Daily)...")
        pivots_15m = self.extractor.extract_pivots_zero_lookahead(df_15m, k_values=[3, 5], source_name='15M')
        pivots_h1 = self.extractor.extract_pivots_zero_lookahead(df_h1, k_values=[2, 3, 5], source_name='H1')
        sessions = self.extractor.extract_session_and_daily_levels(df_5m)
        all_candidate_levels = pivots_15m + pivots_h1 + sessions
        print(f"      Total candidates pool: {len(all_candidate_levels)} levels.")

        print("[3/4] Scanning 5M candles for Zone interactions & sweeps...")
        events = []
        n = len(df_5m)
        highs = df_5m['high'].values
        lows = df_5m['low'].values
        opens = df_5m['open'].values
        closes = df_5m['close'].values
        vols = df_5m['volume'].values
        atr_vals = atr_5m.values
        vol_smas = vol_sma_5m.values
        timestamps = df_5m.index

        # Keep track of active zones cache to optimize execution speed
        last_zone_update_time = None
        cached_res_zones = []
        cached_sup_zones = []

        # We start when we have enough history and stop before time barrier
        start_idx = 200
        end_idx = n - self.time_barrier_bars

        last_logged_pct = -1

        for i in range(start_idx, end_idx):
            t = timestamps[i]
            c_high = highs[i]
            c_low = lows[i]
            c_open = opens[i]
            c_close = closes[i]
            c_atr = atr_vals[i]
            c_vol = vols[i]
            c_vol_sma = vol_smas[i]
            c_trend = macro_trend_dir[i]

            if c_atr <= 0.05:
                continue

            # Update active zones once every 30 minutes (6 bars) for speed
            if last_zone_update_time is None or (t - last_zone_update_time).total_seconds() >= 1800:
                cached_res_zones = self.extractor.build_active_zones_at_time(t, all_candidate_levels, c_atr, "RESISTANCE")
                cached_sup_zones = self.extractor.build_active_zones_at_time(t, all_candidate_levels, c_atr, "SUPPORT")
                last_zone_update_time = t

            # --- Check A: RESISTANCE ZONE INTERACTION (Potential SHORT Sweep) ---
            for z in cached_res_zones:
                if z['confluence_count'] < self.min_confluence:
                    continue
                # Condition: Price reached into the zone (High >= zone_bottom)
                # And wick rejection: Close is below High (left an upper wick)
                if c_high >= z['zone_bottom'] and c_close < c_high:
                    candle_range = max(c_high - c_low, 0.01)
                    upper_wick = c_high - max(c_open, c_close)
                    wick_ratio = upper_wick / candle_range

                    # Must have at least a decent upper wick (>= 25% of candle range)
                    if wick_ratio >= 0.25:
                        penetration = (c_high - z['zone_bottom']) / c_atr
                        event = {
                            "timestamp": t,
                            "trade_type": "SHORT",
                            "entry_price": c_close - self.spread_cost,  # sell at bid
                            "initial_sl": c_high + (0.2 * c_atr),        # SL above rejection wick
                            "zone_center": z['center_price'],
                            "zone_bottom": z['zone_bottom'],
                            "zone_top": z['zone_top'],
                            "zone_width_atr": z['width'] / c_atr,
                            "confluence_count": z['confluence_count'],
                            "levels_in_cluster": z['levels_in_cluster'],
                            "wick_ratio": wick_ratio,
                            "penetration_atr": penetration,
                            "vol_ratio": c_vol / max(c_vol_sma, 1.0),
                            "macro_trend": -1 if c_trend == -1 else 0,   # aligned with macro downtrend?
                            "atr": c_atr,
                            "bar_idx": i
                        }
                        events.append(event)
                        break  # Only one interaction per candle

            # --- Check B: SUPPORT ZONE INTERACTION (Potential LONG Sweep) ---
            for z in cached_sup_zones:
                if z['confluence_count'] < self.min_confluence:
                    continue
                # Condition: Price reached down into the zone (Low <= zone_top)
                # And wick rejection: Close is above Low (left a lower wick)
                if c_low <= z['zone_top'] and c_close > c_low:
                    candle_range = max(c_high - c_low, 0.01)
                    lower_wick = min(c_open, c_close) - c_low
                    wick_ratio = lower_wick / candle_range

                    if wick_ratio >= 0.25:
                        penetration = (z['zone_top'] - c_low) / c_atr
                        event = {
                            "timestamp": t,
                            "trade_type": "LONG",
                            "entry_price": c_close + self.spread_cost,   # buy at ask
                            "initial_sl": c_low - (0.2 * c_atr),         # SL below rejection wick
                            "zone_center": z['center_price'],
                            "zone_bottom": z['zone_bottom'],
                            "zone_top": z['zone_top'],
                            "zone_width_atr": z['width'] / c_atr,
                            "confluence_count": z['confluence_count'],
                            "levels_in_cluster": z['levels_in_cluster'],
                            "wick_ratio": wick_ratio,
                            "penetration_atr": penetration,
                            "vol_ratio": c_vol / max(c_vol_sma, 1.0),
                            "macro_trend": 1 if c_trend == 1 else 0,     # aligned with macro uptrend?
                            "atr": c_atr,
                            "bar_idx": i
                        }
                        events.append(event)
                        break

            pct = int((i - start_idx) / (end_idx - start_idx) * 100)
            if pct % 25 == 0 and pct != last_logged_pct:
                print(f"      Scanned {pct}% of bars... Found {len(events)} candidate events so far.")
                last_logged_pct = pct

        print(f"[4/4] Labeling outcomes via Sequential Triple-Barrier Method...")
        events_df = self._label_triple_barrier(events, highs, lows, timestamps)
        
        # Purge consecutive / overlapping events within 6 bars (30 min) to avoid correlated samples
        purged_df = self._purge_overlapping_samples(events_df, embargo_bars=6)
        print(f"      Total raw events: {len(events_df)} -> Purged independent events: {len(purged_df)}")
        
        return purged_df

    def _label_triple_barrier(
        self,
        events: List[Dict],
        highs: np.ndarray,
        lows: np.ndarray,
        timestamps: pd.DatetimeIndex
    ) -> pd.DataFrame:
        labeled = []
        for ev in events:
            idx = ev['bar_idx']
            entry = ev['entry_price']
            sl = ev['initial_sl']
            atr = ev['atr']
            ttype = ev['trade_type']
            sl_dist = abs(entry - sl)

            # Balanced TP: 1.5x ATR (or minimum 1.2x SL distance)
            tp_dist = max(atr * self.profit_target_atr, sl_dist * 1.2)
            
            if ttype == "SHORT":
                tp = entry - tp_dist
            else:
                tp = entry + tp_dist

            outcome = -1  # 1 = Win (TP hit first), 0 = Loss (SL hit first), -1 = Timeout
            bars_held = 0
            exit_price = entry

            # Scan forward bar-by-bar strictly sequentially
            for step in range(1, self.time_barrier_bars + 1):
                fwd_idx = idx + step
                fwd_h = highs[fwd_idx]
                fwd_l = lows[fwd_idx]
                bars_held = step

                if ttype == "SHORT":
                    # For short: SL hit if high >= sl; TP hit if low <= tp
                    hit_sl = (fwd_h >= sl)
                    hit_tp = (fwd_l <= tp)
                    if hit_sl and hit_tp:
                        # Ambiguous intra-bar: conservative assumption is loss
                        outcome = 0
                        exit_price = sl
                        break
                    elif hit_sl:
                        outcome = 0
                        exit_price = sl
                        break
                    elif hit_tp:
                        outcome = 1
                        exit_price = tp
                        break
                else:
                    # For long: SL hit if low <= sl; TP hit if high >= tp
                    hit_sl = (fwd_l <= sl)
                    hit_tp = (fwd_h >= tp)
                    if hit_sl and hit_tp:
                        outcome = 0
                        exit_price = sl
                        break
                    elif hit_sl:
                        outcome = 0
                        exit_price = sl
                        break
                    elif hit_tp:
                        outcome = 1
                        exit_price = tp
                        break

            if outcome == -1:
                # Timed out without touching SL or TP
                # Outcome based on whether trade was in net profit after costs
                last_idx = idx + self.time_barrier_bars
                exit_price = lows[last_idx] if ttype == "SHORT" else highs[last_idx]
                pnl = (entry - exit_price) if ttype == "SHORT" else (exit_price - entry)
                outcome = 1 if pnl > 0 else 0

            pnl = (entry - exit_price) if ttype == "SHORT" else (exit_price - entry)
            r_return = pnl / sl_dist

            ev['target_price'] = round(tp, 2)
            ev['exit_price'] = round(exit_price, 2)
            ev['bars_held'] = bars_held
            ev['outcome'] = outcome
            ev['r_return'] = round(r_return, 2)
            labeled.append(ev)

        return pd.DataFrame(labeled)

    def _purge_overlapping_samples(self, df: pd.DataFrame, embargo_bars: int = 6) -> pd.DataFrame:
        if df.empty:
            return df
        df = df.sort_values('bar_idx').reset_index(drop=True)
        keep_indices = []
        last_kept_bar = -999

        for idx, row in df.iterrows():
            if row['bar_idx'] >= last_kept_bar + embargo_bars:
                keep_indices.append(idx)
                last_kept_bar = row['bar_idx']

        return df.loc[keep_indices].reset_index(drop=True)
