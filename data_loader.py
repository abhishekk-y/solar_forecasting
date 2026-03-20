"""
Ultimate Data Loader — Uses ALL available sensor data
Both plants, weather data (irradiation, temperature), and generation data
"""

import os
import pandas as pd
import numpy as np
from utils import print_step, validate_dataframe


def load_and_merge_plant_data(gen_path, weather_path, plant_name="Plant"):
    """
    Load and merge generation + weather for a plant.
    Aggregates multi-inverter generation to plant-level,
    then merges with weather sensor data.
    """
    print_step(1, f"Loading {plant_name} Data")
    
    gen_df = pd.read_csv(gen_path)
    print(f"    Generation: {gen_df.shape}")
    
    gen_df['DATE_TIME'] = pd.to_datetime(gen_df['DATE_TIME'], dayfirst=True)
    
    # Aggregate across inverters per timestamp
    gen_agg = gen_df.groupby('DATE_TIME').agg({
        'DC_POWER': 'sum',
        'AC_POWER': 'sum',
        'DAILY_YIELD': 'mean',
        'TOTAL_YIELD': 'mean'
    }).reset_index()
    print(f"    After inverter aggregation: {gen_agg.shape}")
    
    # Load weather
    weather_df = pd.read_csv(weather_path)
    print(f"    Weather: {weather_df.shape}")
    weather_df['DATE_TIME'] = pd.to_datetime(weather_df['DATE_TIME'])
    weather_cols = ['DATE_TIME', 'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'IRRADIATION']
    weather_df = weather_df[weather_cols]
    
    # Merge on datetime
    merged = pd.merge(gen_agg, weather_df, on='DATE_TIME', how='inner')
    print(f"    Merged: {merged.shape}")
    
    return merged


def load_all_data(gen1_path, weather1_path, gen2_path=None, weather2_path=None):
    """Load all available plant data"""
    print("\n" + "=" * 70)
    print("  STEP 1: DATA LOADING")
    print("=" * 70)
    
    plant1 = load_and_merge_plant_data(gen1_path, weather1_path, "Plant 1")
    plant1['PLANT_ID'] = 1
    
    all_data = [plant1]
    
    if gen2_path and os.path.exists(gen2_path) and weather2_path and os.path.exists(weather2_path):
        plant2 = load_and_merge_plant_data(gen2_path, weather2_path, "Plant 2")
        plant2['PLANT_ID'] = 2
        all_data.append(plant2)
    
    combined = pd.concat(all_data, ignore_index=True)
    combined = combined.sort_values('DATE_TIME').reset_index(drop=True)
    combined = combined.set_index('DATE_TIME').sort_index()
    
    print(f"\n  Combined: {combined.shape}")
    print(f"  Columns: {list(combined.columns)}")
    print(f"  Date range: {combined.index.min()} to {combined.index.max()}")
    print(f"  ✓ Data loading complete")
    
    return combined
