import pandas as pd
from candidate_zone_extractor import CandidateZoneExtractor

df_h1 = pd.read_csv('data/raw_2026/XAUUSD_2026_1h.csv')
df_h1['Datetime'] = pd.to_datetime(df_h1['Datetime'])
df_h1 = df_h1.set_index('Datetime').sort_index()

df_5m = pd.read_csv('data/raw_2026/XAUUSD_2026_5m.csv')
df_5m['Datetime'] = pd.to_datetime(df_5m['Datetime'])
df_5m = df_5m.set_index('Datetime').sort_index()

extractor = CandidateZoneExtractor()
# Include 15M / H1 multi-scale
pivots = extractor.extract_pivots_zero_lookahead(df_h1, k_values=[2, 3, 5], source_name='H1')
sessions = extractor.extract_session_and_daily_levels(df_5m)
all_lvls = pivots + sessions

nov19 = pd.Timestamp('2026-11-19 00:35:00')
print('Levels confirmed before Nov 19 00:35 near 3750:')
recent_cut = nov19 - pd.Timedelta(days=5)
for l in all_lvls:
    if recent_cut <= l['confirmed_time'] <= nov19 and abs(l['price'] - 3750) < 40:
        print(f"{l['confirmed_time']} | {l['type']} | {l['source']} | Price: {l['price']:.2f}")
