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

nov19 = pd.Timestamp('2026-11-19 00:35:00')
print('=== All Confirmed Levels in last 48h before Nov 19 00:35 near 3750 (3730-3770) ===')
recent_cut = nov19 - pd.Timedelta(hours=48)
for l in sorted(all_lvls, key=lambda x: x['confirmed_time']):
    if recent_cut <= l['confirmed_time'] <= nov19 and 3730 <= l['price'] <= 3770:
        print(f"{l['confirmed_time']} | {l['type']:10s} | {l['source']:12s} | Price: {l['price']:.2f}")
