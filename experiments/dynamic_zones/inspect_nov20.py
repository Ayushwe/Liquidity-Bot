import pandas as pd
from candidate_zone_extractor import CandidateZoneExtractor

df_15m = pd.read_csv('data/raw_2026/XAUUSD_2026_15m.csv')
df_15m['Datetime'] = pd.to_datetime(df_15m['Datetime'])
df_15m = df_15m.set_index('Datetime').sort_index()

df_h1 = pd.read_csv('data/raw_2026/XAUUSD_2026_1h.csv')
df_h1['Datetime'] = pd.to_datetime(df_h1['Datetime'])
df_h1 = df_h1.set_index('Datetime').sort_index()

df_5m = pd.read_csv('data/raw_2026/XAUUSD_2026_5m.csv')
df_5m['Datetime'] = pd.to_datetime(df_5m['Datetime'])
df_5m = df_5m.set_index('Datetime').sort_index()

extractor = CandidateZoneExtractor()
pivots_15m = extractor.extract_pivots_zero_lookahead(df_15m, k_values=[3, 5], source_name='15M')
pivots_h1 = extractor.extract_pivots_zero_lookahead(df_h1, k_values=[2, 3, 5], source_name='H1')
sessions = extractor.extract_session_and_daily_levels(df_5m)
all_lvls = pivots_15m + pivots_h1 + sessions

atr_5m = extractor.calculate_atr(df_5m)

for target_time_str in ["2026-11-20 03:55:00", "2026-11-20 05:30:00"]:
    target_time = pd.Timestamp(target_time_str)
    if target_time in df_5m.index:
        c_price = df_5m.loc[target_time, 'close']
        c_atr = atr_5m.loc[target_time]
        print(f"\n========================================================")
        print(f"ACTIVE ZONES AT: {target_time} | Price: {c_price:.2f} | ATR: {c_atr:.2f}")
        print(f"========================================================")
        
        res = extractor.build_active_zones_at_time(target_time, all_lvls, c_atr, "RESISTANCE")
        sup = extractor.build_active_zones_at_time(target_time, all_lvls, c_atr, "SUPPORT")
        
        near_r = [z for z in res if abs(z['center_price'] - c_price) <= 25.0]
        near_s = [z for z in sup if abs(z['center_price'] - c_price) <= 25.0]
        
        print("Resistance Zones:")
        for z in near_r:
            print(f"  [{z['zone_bottom']} - {z['zone_top']}] (Center: {z['center_price']}) Confluence: {z['confluence_count']} ({', '.join(z['sources'])})")
            
        print("Support Zones:")
        for z in near_s:
            print(f"  [{z['zone_bottom']} - {z['zone_top']}] (Center: {z['center_price']}) Confluence: {z['confluence_count']} ({', '.join(z['sources'])})")
