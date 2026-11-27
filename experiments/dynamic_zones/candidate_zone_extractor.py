import os
import numpy as np
import pandas as pd
from typing import List, Dict, Optional

class CandidateZoneExtractor:
    """
    Step 1: Multi-scale Confluent Zone Extractor with Zero Lookahead.
    Extracts:
      1. Multi-scale fractal pivots (H1 / 15M) confirmed strictly after k-right bars.
      2. Daily Liquidity (PDH / PDL).
      3. Session Liquidity (Asian Range High / Low: 00:00 - 07:00 UTC).
      4. Round psychological numbers (e.g., XX00, XX50).
      5. Merges adjacent overlapping levels into ATR-based Zones (Supply / Demand bands).
    """

    def __init__(
        self,
        atr_window: int = 14,
        zone_half_width_atr: float = 0.25,  # zone thickness = 0.5 * ATR
        max_level_age_hours: float = 72.0   # keep active levels from last 3 days
    ):
        self.atr_window = atr_window
        self.zone_half_width_atr = zone_half_width_atr
        self.max_level_age_hours = max_level_age_hours

    def calculate_atr(self, df: pd.DataFrame) -> pd.Series:
        high = df['high']
        low = df['low']
        close = df['close']
        prev_close = close.shift(1)
        
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=self.atr_window, min_periods=1).mean()

    def extract_pivots_zero_lookahead(
        self, 
        df: pd.DataFrame, 
        k_values: List[int] = [3, 5, 8],
        source_name: str = "H1"
    ) -> List[Dict]:
        """
        Extracts fractal swing highs and lows.
        Zero lookahead: A pivot at bar i is ONLY confirmed at bar i + k!
        """
        highs = df['high'].values
        lows = df['low'].values
        times = df.index
        n = len(df)
        pivots = []

        for k in k_values:
            for i in range(k, n - k):
                # Pivot High check
                is_high = True
                curr_h = highs[i]
                for offset in range(1, k + 1):
                    if highs[i - offset] >= curr_h or highs[i + offset] > curr_h:
                        is_high = False
                        break
                if is_high:
                    pivots.append({
                        "event_time": times[i],              # When high physically occurred
                        "confirmed_time": times[i + k],      # First moment algorithm is allowed to know!
                        "price": curr_h,
                        "type": "RESISTANCE",
                        "source": f"{source_name}_Pivot_k{k}"
                    })

                # Pivot Low check
                is_low = True
                curr_l = lows[i]
                for offset in range(1, k + 1):
                    if lows[i - offset] <= curr_l or lows[i + offset] < curr_l:
                        is_low = False
                        break
                if is_low:
                    pivots.append({
                        "event_time": times[i],
                        "confirmed_time": times[i + k],
                        "price": curr_l,
                        "type": "SUPPORT",
                        "source": f"{source_name}_Pivot_k{k}"
                    })

        return pivots

    def extract_session_and_daily_levels(self, df: pd.DataFrame) -> List[Dict]:
        """
        Extracts:
        - PDH / PDL (Previous Day High / Low) confirmed at 00:00 UTC
        - Asian Range (00:00 - 07:00 UTC) High / Low confirmed at 07:00 UTC
        """
        levels = []
        df_utc = df.copy()
        if not isinstance(df_utc.index, pd.DatetimeIndex):
            df_utc.index = pd.to_datetime(df_utc.index)

        # 1. Daily levels (PDH / PDL)
        daily_groups = df_utc.groupby(df_utc.index.date)
        days = list(daily_groups.groups.keys())
        for idx in range(1, len(days)):
            prev_day = days[idx - 1]
            curr_day = days[idx]
            prev_data = daily_groups.get_group(prev_day)
            pdh = prev_data['high'].max()
            pdl = prev_data['low'].min()
            
            # Confirmed right at midnight of current day
            confirm_time = pd.Timestamp(curr_day).tz_localize(df_utc.index.tz) if df_utc.index.tz else pd.Timestamp(curr_day)
            levels.append({
                "event_time": confirm_time,
                "confirmed_time": confirm_time,
                "price": pdh,
                "type": "RESISTANCE",
                "source": "PDH"
            })
            levels.append({
                "event_time": confirm_time,
                "confirmed_time": confirm_time,
                "price": pdl,
                "type": "SUPPORT",
                "source": "PDL"
            })

        # 2. Asian Range (00:00 - 07:00 UTC)
        for day in days:
            day_data = daily_groups.get_group(day)
            asian_mask = (day_data.index.hour >= 0) & (day_data.index.hour < 7)
            asian_bars = day_data[asian_mask]
            if len(asian_bars) >= 4:
                asia_high = asian_bars['high'].max()
                asia_low = asian_bars['low'].min()
                # Confirmed at 07:00 UTC
                confirm_time = asian_bars.index[-1] + pd.Timedelta(minutes=5)
                levels.append({
                    "event_time": asian_bars.index[-1],
                    "confirmed_time": confirm_time,
                    "price": asia_high,
                    "type": "RESISTANCE",
                    "source": "Asia_High"
                })
                levels.append({
                    "event_time": asian_bars.index[-1],
                    "confirmed_time": confirm_time,
                    "price": asia_low,
                    "type": "SUPPORT",
                    "source": "Asia_Low"
                })

        return levels

    def build_active_zones_at_time(
        self,
        current_time: pd.Timestamp,
        all_candidate_levels: List[Dict],
        current_atr: float,
        level_type: str = "RESISTANCE"
    ) -> List[Dict]:
        """
        Takes all confirmed levels up to current_time,
        Filters out levels older than max_level_age_hours,
        and clusters overlapping levels into ATR-scaled Zones.
        """
        half_width = current_atr * self.zone_half_width_atr
        cutoff_time = current_time - pd.Timedelta(hours=self.max_level_age_hours)

        active = [
            lvl for lvl in all_candidate_levels
            if lvl['type'] == level_type
            and lvl['confirmed_time'] <= current_time
            and lvl['confirmed_time'] >= cutoff_time
        ]

        if not active:
            return []

        # Sort active levels by price
        active = sorted(active, key=lambda x: x['price'])

        # Cluster into overlapping zones
        zones = []
        curr_cluster = [active[0]]

        for lvl in active[1:]:
            prev_price = curr_cluster[-1]['price']
            # If within 1.0 ATR of the cluster, merge
            if (lvl['price'] - prev_price) <= (current_atr * 0.75):
                curr_cluster.append(lvl)
            else:
                # Close current cluster and create zone
                zones.append(self._create_zone_dict(curr_cluster, half_width))
                curr_cluster = [lvl]

        if curr_cluster:
            zones.append(self._create_zone_dict(curr_cluster, half_width))

        return zones

    def _create_zone_dict(self, cluster: List[Dict], half_width: float) -> Dict:
        prices = [x['price'] for x in cluster]
        sources = list(set([x['source'] for x in cluster]))
        center_price = float(np.mean(prices))
        zone_bottom = float(min(prices) - half_width)
        zone_top = float(max(prices) + half_width)
        
        return {
            "center_price": round(center_price, 2),
            "zone_bottom": round(zone_bottom, 2),
            "zone_top": round(zone_top, 2),
            "width": round(zone_top - zone_bottom, 2),
            "confluence_count": len(sources),
            "sources": sources,
            "levels_in_cluster": len(cluster)
        }
