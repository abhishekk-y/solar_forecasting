"""
Data loading module for solar power forecasting
Loads Kaggle solar dataset and NASA weather dataset
"""

import os
import pandas as pd
import numpy as np
from utils import print_step, get_data_path, validate_dataframe


def load_kaggle_generation_data(filepath):
    """
    Load Kaggle Solar Plant Generation Data
    
    Args:
        filepath: Path to Plant_1_Generation_Data.csv
        
    Returns:
        DataFrame with generation data
    """
    print_step(1, "Loading Kaggle Generation Data")
    
    df = pd.read_csv(filepath)
    print(f"  Loaded shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    
    return df


def load_kaggle_weather_data(filepath):
    """
    Load Kaggle Weather Sensor Data
    
    Args:
        filepath: Path to Plant_1_Weather_Sensor_Data.csv
        
    Returns:
        DataFrame with weather data
    """
    print_step(2, "Loading Kaggle Weather Data")
    
    df = pd.read_csv(filepath)
    print(f"  Loaded shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    
    return df


def load_nasa_weather_data(filepath):
    """
    Load NASA POWER Weather Dataset
    
    Args:
        filepath: Path to NASA weather CSV file
        
    Returns:
        DataFrame with NASA weather data
    """
    print_step(3, "Loading NASA Weather Data")
    
    if not os.path.exists(filepath):
        print(f"  ⚠ Warning: NASA data file not found at {filepath}")
        print("  → You can download from: https://power.larc.nasa.gov/")
        print("  → Select: Point Data, PSA, Time Series")
        print("  → Latitude: 19-24°N, Longitude: 70-76°E (India)")
        print("  → Variables: ALLSKY_SFC_SW_DWN, T2M, RH2M, WS2M, CLOUD_AMT")
        return None
    
    df = pd.read_csv(filepath)
    print(f"  Loaded shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    
    return df


def load_temperature_data(filepath):
    """
    Load Temperature Data by Station
    
    Args:
        filepath: Path to temperature.csv
        
    Returns:
        DataFrame with temperature data
    """
    print_step(4, "Loading Temperature Data")
    
    if not os.path.exists(filepath):
        print(f"  ⚠ Warning: Temperature data not found at {filepath}")
        return None
    
    df = pd.read_csv(filepath)
    print(f"  Loaded shape: {df.shape}")
    
    # Convert date to datetime
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    
    return df


def load_rainfall_data(filepath):
    """
    Load Daily Rainfall Data by State
    
    Args:
        filepath: Path to daily-rainfall-at-state-level.csv
        
    Returns:
        DataFrame with rainfall data
    """
    print_step(5, "Loading Rainfall Data")
    
    if not os.path.exists(filepath):
        print(f"  ⚠ Warning: Rainfall data not found at {filepath}")
        return None
    
    df = pd.read_csv(filepath)
    print(f"  Loaded shape: {df.shape}")
    
    # Convert date to datetime
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    
    # Extract actual rainfall and drop others
    if 'actual' in df.columns:
        df['rainfall'] = pd.to_numeric(df['actual'], errors='coerce')
    
    return df


def merge_datasets(kaggle_gen, kaggle_weather, nasa_weather=None, temperature_data=None, rainfall_data=None):
    """
    Merge Kaggle generation, Kaggle weather, NASA weather, temperature, and rainfall data
    
    Args:
        kaggle_gen: Generation data DataFrame
        kaggle_weather: Weather sensor data DataFrame
        nasa_weather: Optional NASA weather data DataFrame
        temperature_data: Optional temperature data DataFrame
        rainfall_data: Optional rainfall data DataFrame
        
    Returns:
        Merged DataFrame
    """
    print_step(6, "Merging Datasets")
    
    # Check for datetime columns and standardize
    # Try multiple datetime formats for compatibility
    
    if 'DATE_TIME' in kaggle_gen.columns:
        try:
            # Try ISO format first
            kaggle_gen['DATE_TIME'] = pd.to_datetime(kaggle_gen['DATE_TIME'])
        except:
            try:
                # Try DD-MM-YYYY format
                kaggle_gen['DATE_TIME'] = pd.to_datetime(
                    kaggle_gen['DATE_TIME'], 
                    format='%d-%m-%Y %H:%M'
                )
            except:
                print("  Warning: Could not parse generation datetime")
    
    if 'DATE_TIME' in kaggle_weather.columns:
        try:
            # Try ISO format first
            kaggle_weather['DATE_TIME'] = pd.to_datetime(kaggle_weather['DATE_TIME'])
        except:
            try:
                # Try DD-MM-YYYY format
                kaggle_weather['DATE_TIME'] = pd.to_datetime(
                    kaggle_weather['DATE_TIME'], 
                    format='%d-%m-%Y %H:%M'
                )
            except:
                print("  Warning: Could not parse weather datetime")
    
    # Merge Kaggle generation and weather data
    # Try to merge on common keys
    # First, try merging on ['DATE_TIME', 'PLANT_ID', 'SOURCE_KEY']
    common_keys = [col for col in ['DATE_TIME', 'PLANT_ID', 'SOURCE_KEY'] 
                   if col in kaggle_gen.columns and col in kaggle_weather.columns]
    
    if len(common_keys) > 1:
        merged = pd.merge(
            kaggle_gen, 
            kaggle_weather, 
            on=common_keys, 
            how='left'
        )
        print(f"  After merging Kaggle data on {common_keys}: {merged.shape}")
    else:
        # If not enough common keys, merge on DATE_TIME only
        merged = pd.merge(
            kaggle_gen, 
            kaggle_weather[['DATE_TIME'] + [col for col in kaggle_weather.columns if col != 'DATE_TIME']],
            on='DATE_TIME', 
            how='left',
            suffixes=('', '_weather')
        )
        print(f"  After merging Kaggle data on DATE_TIME: {merged.shape}")
    
    # If result is empty, just use generation data
    if len(merged) == 0:
        print("  ⚠ Merge resulted in 0 rows, using generation data only")
        merged = kaggle_gen.copy()
    
    # Merge with NASA data if available
    if nasa_weather is not None:
        # Try to identify datetime column in NASA data
        datetime_col = None
        for col in nasa_weather.columns:
            if col.lower() in ['date', 'datetime', 'time', 'timestamp', 'date_time']:
                datetime_col = col
                break
        
        if datetime_col:
            nasa_weather['DATE_TIME'] = pd.to_datetime(nasa_weather[datetime_col])
            nasa_weather = nasa_weather.drop(columns=[datetime_col])
            
            merged = pd.merge(
                merged, 
                nasa_weather, 
                on='DATE_TIME', 
                how='left'
            )
            print(f"  After merging NASA data: {merged.shape}")
    
    # Merge with Temperature data if available
    if temperature_data is not None and len(temperature_data) > 0:
        try:
            # Extract average temperature by date and state
            temp_agg = temperature_data.groupby(['date', 'state_name'])['average_temperature'].mean().reset_index()
            temp_agg['date'] = pd.to_datetime(temp_agg['date'])
            
            # Add date column to merged for joining
            if 'DATE_TIME' in merged.columns:
                merged['date'] = merged['DATE_TIME'].dt.date
            
            # Merge temperature data
            merged = pd.merge(
                merged,
                temp_agg.rename(columns={'average_temperature': 'avg_temperature'}),
                on='date',
                how='left'
            )
            print(f"  After merging Temperature data: {merged.shape}")
        except Exception as e:
            print(f"  Warning: Could not merge temperature data - {e}")
    
    # Merge with Rainfall data if available
    if rainfall_data is not None and len(rainfall_data) > 0:
        try:
            # Prepare rainfall data
            rainfall_agg = rainfall_data.groupby(['date', 'state_name'])['rainfall'].mean().reset_index()
            rainfall_agg['date'] = pd.to_datetime(rainfall_agg['date']).dt.date
            
            # Add date column to merged if not already there
            if 'date' not in merged.columns and 'DATE_TIME' in merged.columns:
                merged['date'] = merged['DATE_TIME'].dt.date
            
            # Merge rainfall data
            merged = pd.merge(
                merged,
                rainfall_agg.rename(columns={'rainfall': 'daily_rainfall'}),
                on='date',
                how='left'
            )
            print(f"  After merging Rainfall data: {merged.shape}")
        except Exception as e:
            print(f"  Warning: Could not merge rainfall data - {e}")
    
    # Standardize column names
    # Rename IRRADIATION to IRRADIANCE if it exists
    if 'IRRADIATION' in merged.columns:
        merged = merged.rename(columns={'IRRADIATION': 'IRRADIANCE'})
    
    # Standardize temperature column names
    if 'AMBIENT_TEMPERATURE' not in merged.columns and 'Ambient_temperature' in merged.columns:
        merged = merged.rename(columns={'Ambient_temperature': 'AMBIENT_TEMPERATURE'})
    
    return merged


def preprocess_datetime(df):
    """
    Ensure DATE_TIME is properly formatted and set as index
    
    Args:
        df: DataFrame with DATE_TIME column
        
    Returns:
        DataFrame with datetime index
    """
    if 'DATE_TIME' in df.columns:
        try:
            df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'])
        except:
            print("Warning: Could not parse DATE_TIME column")
        
        df = df.sort_values('DATE_TIME')
        df = df.set_index('DATE_TIME')
    
    return df


def load_all_data(kaggle_gen_path, kaggle_weather_path, nasa_weather_path=None, 
                  temperature_path=None, rainfall_path=None):
    """
    Load and merge all datasets
    
    Args:
        kaggle_gen_path: Path to Kaggle generation data
        kaggle_weather_path: Path to Kaggle weather data
        nasa_weather_path: Optional path to NASA weather data
        temperature_path: Optional path to temperature data
        rainfall_path: Optional path to rainfall data
        
    Returns:
        Merged DataFrame with all data
    """
    print("\n" + "="*60)
    print("  STEP 1: DATA LOADING")
    print("="*60)
    
    # Load datasets
    kaggle_gen = load_kaggle_generation_data(kaggle_gen_path)
    kaggle_weather = load_kaggle_weather_data(kaggle_weather_path)
    
    nasa_weather = None
    if nasa_weather_path and os.path.exists(nasa_weather_path):
        nasa_weather = load_nasa_weather_data(nasa_weather_path)
    
    temperature_data = None
    if temperature_path and os.path.exists(temperature_path):
        temperature_data = load_temperature_data(temperature_path)
    
    rainfall_data = None
    if rainfall_path and os.path.exists(rainfall_path):
        rainfall_data = load_rainfall_data(rainfall_path)
    
    # Merge datasets
    merged = merge_datasets(kaggle_gen, kaggle_weather, nasa_weather, 
                           temperature_data, rainfall_data)
    
    # Standardize datetime
    merged = preprocess_datetime(merged)
    
    # Validate
    validate_dataframe(merged, "Merged Dataset")
    
    return merged
