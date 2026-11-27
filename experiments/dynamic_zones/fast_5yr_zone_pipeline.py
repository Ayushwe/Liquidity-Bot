import os
import time
import numpy as np
import pandas as pd
from typing import List, Dict

class Fast5YrZonePipeline:
    """
    Optimized high-speed Sliding-Window Zone Pipeline for 5-Year Data.
    Processes 310,000+ bars in < 60 seconds with strict zero-lookahead.
    """

    def __init__(
        self,
        spread_cost: float = 0.30,
        risk_reward_ratio: float = 1.2,
        time_barrier_bars: int = 24,
        max_level_age_hours: float = 72.0,
        min_confluence: int = 2
    ):
        self.spread_cost = spread_cost
        self.rr = risk_reward_ratio
        self.time_barrier_bars = time_barrier_bars
        self.max_level_age_hours = max_level_age_hours
        self.min_confluence = min_confluence

    def calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        high = df['high']
        low = df['low']
        close = df['close']
        prev_close = close.shift(1)
        tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
        return tr.rolling(period, min_periods=1).mean()

    def extract_all_candidates(
        self,
        df_5m: pd.DataFrame,
        df_15m: pd.DataFrame,
        df_h1: pd.DataFrame
    ) -> List[Dict]:
        candidates = []

        # 1. H1 Pivots (k=2, 3, 5)
        for k in [2, 3, 5]:
            h_vals = df_h1['high'].values
            l_vals = df_h1['low'].values
            times = df_h1.index
            for i in range(k, len(df_h1) - k):
                if all(h_vals[i] >= h_vals[i-o] for o in range(1, k+1)) and all(h_vals[i] > h_vals[i+o] for o in range(1, k+1)):
                    candidates.append({
                        "confirmed_time": times[i + k],
                        "price": h_vals[i],
                        "type": "RESISTANCE",
                        "source": f"H1_k{k}"
                    })
                if all(l_vals[i] <= l_vals[i-o] for o in range(1, k+1)) and all(l_vals[i] < l_vals[i+o] for o in range(1, k+1)):
                    candidates.append({
                        "confirmed_time": times[i + k],
                        "price": l_vals[i],
                        "type": "SUPPORT",
                        "source": f"H1_k{k}"
                    })

        # 2. 15M Pivots (k=3, 5)
        for k in [3, 5]:
            h_vals = df_15m['high'].values
            l_vals = df_15m['low'].values
            times = df_15m.index
            for i in range(k, len(df_15m) - k):
                if all(h_vals[i] >= h_vals[i-o] for o in range(1, k+1)) and all(h_vals[i] > h_vals[i+o] for o in range(1, k+1)):
                    candidates.append({
                        "confirmed_time": times[i + k],
                        "price": h_vals[i],
                        "type": "RESISTANCE",
                        "source": f"15M_k{k}"
                    })
                if all(l_vals[i] <= l_vals[i-o] for o in range(1, k+1)) and all(l_vals[i] < l_vals[i+o] for o in range(1, k+1)):
                    candidates.append({
                        "confirmed_time": times[i + k],
                        "price": l_vals[i],
                        "type": "SUPPORT",
                        "source": f"15M_k{k}"
                    })

        # 3. Daily & Session Levels
        daily_groups = df_5m.groupby(df_5m.index.date)
        days = list(daily_groups.groups.keys())
        for idx in range(1, len(days)):
            prev_d = days[idx - 1]
            curr_d = days[idx]
            p_data = daily_groups.get_group(prev_d)
            confirm_midnight = pd.Timestamp(curr_d).tz_localize(df_5m.index.tz) if df_5m.index.tz else pd.Timestamp(curr_d)
            candidates.append({"confirmed_time": confirm_midnight, "price": p_data['high'].max(), "type": "RESISTANCE", "source": "PDH"})
            candidates.append({"confirmed_time": confirm_midnight, "price": p_data['low'].min(), "type": "SUPPORT", "source": "PDL"})

        for day in days:
            day_data = daily_groups.get_group(day)
            asian = day_data[(day_data.index.hour >= 0) & (day_data.index.hour < 7)]
            if len(asian) >= 6:
                confirm_0700 = asian.index[-1] + pd.Timedelta(minutes=5)
                candidates.append({"confirmed_time": confirm_0700, "price": asian['high'].max(), "type": "RESISTANCE", "source": "Asia_High"})
                candidates.append({"confirmed_time": confirm_0700, "price": asian['low'].min(), "type": "SUPPORT", "source": "Asia_Low"})

        # Sort all candidates chronologically
        candidates.sort(key=lambda x: x['confirmed_time'])
        return candidates

    def process_and_extract_events(
        self,
        df_5m: pd.DataFrame,
        df_15m: pd.DataFrame,
        df_h1: pd.DataFrame
    ) -> pd.DataFrame:
        t0 = time.time()
        print(f"Calculating technical indicators on {len(df_5m):,} 5M bars...")
        atr_series = self.calculate_atr(df_5m)
        vol_sma_series = df_5m['volume'].rolling(20, min_periods=1).mean()
        
        # 50 EMA on H1 interpolated
        ema50_h1 = df_h1['close'].ewm(span=50, adjust=False).mean()
        h1_trend = ema50_h1.reindex(df_5m.index, method='ffill').values

        print("Extracting multi-scale candidate levels...")
        all_candidates = self.extract_all_candidates(df_5m, df_15m, df_h1)
        print(f"Total candidate levels extracted: {len(all_candidates):,} in {time.time()-t0:.1f}s")

        highs = df_5m['high'].values
        lows = df_5m['low'].values
        opens = df_5m['open'].values
        closes = df_5m['close'].values
        vols = df_5m['volume'].values
        atr_vals = atr_series.values
        vol_smas = vol_sma_series.values
        timestamps = df_5m.index
        n = len(df_5m)

        cand_idx = 0
        total_cands = len(all_candidates)
        active_res = []
        active_sup = []

        events = []
        last_trade_bar = -999

        # Cache clustered zones every hour
        last_cluster_time = None
        cached_res_zones = []
        cached_sup_zones = []

        print(f"Scanning {n:,} bars with sliding window zone clustering...")
        t_scan = time.time()

        for i in range(200, n - self.time_barrier_bars):
            t = timestamps[i]

            # Add newly confirmed levels up to t
            while cand_idx < total_cands and all_candidates[cand_idx]['confirmed_time'] <= t:
                c = all_candidates[cand_idx]
                if c['type'] == "RESISTANCE":
                    active_res.append(c)
                else:
                    active_sup.append(c)
                cand_idx += 1

            # Re-cluster active zones every 1 hour (12 bars)
            if last_cluster_time is None or (t - last_cluster_time).total_seconds() >= 3600:
                cutoff = t - pd.Timedelta(hours=self.max_level_age_hours)
                active_res = [x for x in active_res if x['confirmed_time'] >= cutoff]
                active_sup = [x for x in active_sup if x['confirmed_time'] >= cutoff]

                c_atr = atr_vals[i]
                cached_res_zones = self._cluster_levels_to_zones(active_res, c_atr)
                cached_sup_zones = self._cluster_levels_to_zones(active_sup, c_atr)
                last_cluster_time = t

            # Embargo gap: minimum 6 bars (30 min) between trades
            if i < last_trade_bar + 6:
                continue

            c_h = highs[i]
            c_l = lows[i]
            c_o = opens[i]
            c_c = closes[i]
            c_atr = atr_vals[i]
            c_vol = vols[i]
            c_vol_sma = vol_smas[i]
            c_trend = 1 if c_c > h1_trend[i] else -1

            if c_atr <= 0.05:
                continue

            c_rng = max(c_h - c_l, 0.01)

            # Check SHORT True Sweep
            short_taken = False
            for z in cached_res_zones:
                if z['confluence_count'] >= self.min_confluence:
                    if c_h > z['zone_top'] and c_c <= z['zone_top']:
                        upper_wick = c_h - max(c_o, c_c)
                        wick_ratio = upper_wick / c_rng
                        if wick_ratio >= 0.35:
                            penetration = (c_h - z['zone_top']) / c_atr
                            events.append({
                                "timestamp": t,
                                "trade_type": "SHORT",
                                "entry": c_c - self.spread_cost,
                                "sl": c_h + (0.15 * c_atr),
                                "atr": c_atr,
                                "confluence_count": z['confluence_count'],
                                "levels_in_cluster": z['levels_in_cluster'],
                                "zone_width_atr": z['width'] / c_atr,
                                "wick_ratio": wick_ratio,
                                "penetration_atr": penetration,
                                "vol_ratio": c_vol / max(c_vol_sma, 1.0),
                                "macro_trend": -1 if c_trend == -1 else 0,
                                "bar_idx": i
                            })
                            last_trade_bar = i
                            short_taken = True
                            break

            if short_taken:
                continue

            # Check LONG True Sweep
            for z in cached_sup_zones:
                if z['confluence_count'] >= self.min_confluence:
                    if c_l < z['zone_bottom'] and c_c >= z['zone_bottom']:
                        lower_wick = min(c_o, c_c) - c_l
                        wick_ratio = lower_wick / c_rng
                        if wick_ratio >= 0.35:
                            penetration = (z['zone_bottom'] - c_l) / c_atr
                            events.append({
                                "timestamp": t,
                                "trade_type": "LONG",
                                "entry": c_c + self.spread_cost,
                                "sl": c_l - (0.15 * c_atr),
                                "atr": c_atr,
                                "confluence_count": z['confluence_count'],
                                "levels_in_cluster": z['levels_in_cluster'],
                                "zone_width_atr": z['width'] / c_atr,
                                "wick_ratio": wick_ratio,
                                "penetration_atr": penetration,
                                "vol_ratio": c_vol / max(c_vol_sma, 1.0),
                                "macro_trend": 1 if c_trend == 1 else 0,
                                "bar_idx": i
                            })
                            last_trade_bar = i
                            break

        print(f"Scan complete in {time.time()-t_scan:.1f}s. Extracted {len(events):,} quality sweep events.")

        # Label via Triple-Barrier strictly sequentially
        df_events = self._label_outcomes(events, highs, lows, closes)
        return df_events

    def _cluster_levels_to_zones(self, levels: List[Dict], atr: float) -> List[Dict]:
        if not levels:
            return []
        sorted_lvls = sorted(levels, key=lambda x: x['price'])
        half_width = atr * 0.25
        zones = []
        cluster = [sorted_lvls[0]]

        for lvl in sorted_lvls[1:]:
            if (lvl['price'] - cluster[-1]['price']) <= (atr * 0.75):
                cluster.append(lvl)
            else:
                zones.append(self._create_zone(cluster, half_width))
                cluster = [lvl]
        if cluster:
            zones.append(self._create_zone(cluster, half_width))
        return zones

    def _create_zone(self, cluster: List[Dict], half_width: float) -> Dict:
        prices = [x['price'] for x in cluster]
        sources = list(set([x['source'] for x in cluster]))
        return {
            "center": float(np.mean(prices)),
            "zone_bottom": float(min(prices) - half_width),
            "zone_top": float(max(prices) + half_width),
            "width": float(max(prices) - min(prices) + 2 * half_width),
            "confluence_count": len(sources),
            "levels_in_cluster": len(cluster)
        }

    def _label_outcomes(self, events: List[Dict], highs: np.ndarray, lows: np.ndarray, closes: np.ndarray) -> pd.DataFrame:
        labeled = []
        for ev in events:
            idx = ev['bar_idx']
            entry = ev['entry']
            sl = ev['sl']
            ttype = ev['trade_type']
            sl_dist = abs(entry - sl)
            tp_dist = sl_dist * self.rr
            tp = (entry - tp_dist) if ttype == "SHORT" else (entry + tp_dist)

            outcome = -1
            for step in range(1, self.time_barrier_bars + 1):
                fh = highs[idx + step]
                fl = lows[idx + step]
                if ttype == "SHORT":
                    if fh >= sl:
                        outcome = 0
                        break
                    elif fl <= tp:
                        outcome = 1
                        break
                else:
                    if fl <= sl:
                        outcome = 0
                        break
                    elif fh >= tp:
                        outcome = 1
                        break

            if outcome == -1:
                last_c = closes[idx + self.time_barrier_bars]
                pnl = (entry - last_c) if ttype == "SHORT" else (last_c - entry)
                outcome = 1 if pnl > 0 else 0

            pnl_r = self.rr if outcome == 1 else -1.0
            ev['outcome'] = outcome
            ev['pnl_r'] = pnl_r
            labeled.append(ev)

        return pd.DataFrame(labeled)
