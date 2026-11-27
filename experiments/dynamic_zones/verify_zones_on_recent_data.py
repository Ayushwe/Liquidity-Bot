import os
import pandas as pd
from candidate_zone_extractor import CandidateZoneExtractor

def run_test():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_2026 = os.path.join(base_dir, "data", "raw_2026")
    
    # Load H1 and 5M
    df_h1 = pd.read_csv(os.path.join(raw_2026, "XAUUSD_2026_1h.csv"))
    df_h1['Datetime'] = pd.to_datetime(df_h1['Datetime'])
    df_h1.set_index('Datetime', inplace=True)
    df_h1.sort_index(inplace=True)
    
    df_5m = pd.read_csv(os.path.join(raw_2026, "XAUUSD_2026_5m.csv"))
    df_5m['Datetime'] = pd.to_datetime(df_5m['Datetime'])
    df_5m.set_index('Datetime', inplace=True)
    df_5m.sort_index(inplace=True)
    
    print(f"Loaded H1: {len(df_h1)} bars, 5M: {len(df_5m)} bars")
    
    extractor = CandidateZoneExtractor(atr_window=14, zone_half_width_atr=0.25, max_level_age_hours=72.0)
    
    atr_5m = extractor.calculate_atr(df_5m)
    
    print("\nExtracting Zero-Lookahead H1 Multi-scale Pivots (k=3, 5, 8)...")
    h1_pivots = extractor.extract_pivots_zero_lookahead(df_h1, k_values=[3, 5, 8], source_name="H1")
    print(f"Total H1 Pivots extracted: {len(h1_pivots)}")
    
    print("Extracting Session Levels (PDH/PDL and Asian Range High/Low)...")
    session_levels = extractor.extract_session_and_daily_levels(df_5m)
    print(f"Total Session/Daily Levels extracted: {len(session_levels)}")
    
    all_candidate_levels = h1_pivots + session_levels
    print(f"Combined candidate levels pool: {len(all_candidate_levels)}")
    
    # Let's inspect specific time: 2026-11-19 00:35:00 (The user's TradingView trade!)
    test_time = pd.Timestamp("2026-11-19 00:35:00")
    if test_time in df_5m.index:
        current_atr = atr_5m.loc[test_time]
        current_price = df_5m.loc[test_time, 'close']
        print(f"\n========================================================")
        print(f"INSPECTING ACTIVE ZONES AT: {test_time}")
        print(f"Current Price: {current_price:.2f} | 5M ATR: {current_atr:.2f}")
        print(f"========================================================")
        
        res_zones = extractor.build_active_zones_at_time(test_time, all_candidate_levels, current_atr, "RESISTANCE")
        sup_zones = extractor.build_active_zones_at_time(test_time, all_candidate_levels, current_atr, "SUPPORT")
        
        # Filter zones close to current price (within +/- 15 points)
        nearby_res = [z for z in res_zones if abs(z['center_price'] - current_price) <= 15.0]
        nearby_sup = [z for z in sup_zones if abs(z['center_price'] - current_price) <= 15.0]
        
        print("\n--- NEARBY RESISTANCE (SUPPLY) ZONES ---")
        for z in nearby_res:
            print(f"Zone Range: [{z['zone_bottom']} - {z['zone_top']}] (Center: {z['center_price']}) | Width: ${z['width']:.2f}")
            print(f"  -> Confluence Score: {z['confluence_count']} | Levels merged: {z['levels_in_cluster']}")
            print(f"  -> Sources: {', '.join(z['sources'])}")
            
        print("\n--- NEARBY SUPPORT (DEMAND) ZONES ---")
        for z in nearby_sup:
            print(f"Zone Range: [{z['zone_bottom']} - {z['zone_top']}] (Center: {z['center_price']}) | Width: ${z['width']:.2f}")
            print(f"  -> Confluence Score: {z['confluence_count']} | Levels merged: {z['levels_in_cluster']}")
            print(f"  -> Sources: {', '.join(z['sources'])}")
            
    # Also inspect a couple of other key November days:
    for sample_date_str in ["2026-11-10 08:30:00", "2026-11-14 13:00:00"]:
        sample_time = pd.Timestamp(sample_date_str)
        if sample_time in df_5m.index:
            c_atr = atr_5m.loc[sample_time]
            c_price = df_5m.loc[sample_time, 'close']
            print(f"\n========================================================")
            print(f"INSPECTING ACTIVE ZONES AT: {sample_time}")
            print(f"Current Price: {c_price:.2f} | 5M ATR: {c_atr:.2f}")
            print(f"========================================================")
            r_z = extractor.build_active_zones_at_time(sample_time, all_candidate_levels, c_atr, "RESISTANCE")
            s_z = extractor.build_active_zones_at_time(sample_time, all_candidate_levels, c_atr, "SUPPORT")
            
            near_r = [z for z in r_z if abs(z['center_price'] - c_price) <= 15.0]
            near_s = [z for z in s_z if abs(z['center_price'] - c_price) <= 15.0]
            print("Resistance Zones:")
            for z in near_r:
                print(f"  [{z['zone_bottom']} - {z['zone_top']}] Confluence: {z['confluence_count']} ({', '.join(z['sources'])})")
            print("Support Zones:")
            for z in near_s:
                print(f"  [{z['zone_bottom']} - {z['zone_top']}] Confluence: {z['confluence_count']} ({', '.join(z['sources'])})")

if __name__ == "__main__":
    run_test()
