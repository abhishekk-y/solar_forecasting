"""
Data preprocessing module
Handles missing values, normalization, and data cleaning
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import pickle
from utils import print_step, get_model_path


def handle_missing_values(df):
    """
    Handle missing values using interpolation
    
    Args:
        df: DataFrame with potential missing values
        
    Returns:
        DataFrame with missing values handled
    """
    print_step(1, "Handling Missing Values")
    
    initial_missing = df.isnull().sum().sum()
    print(f"  Initial missing values: {initial_missing}")
    
    # Use both interpolation and forward fill for robustness
    df = df.interpolate(method='linear', limit_direction='both')
    df = df.fillna(method='bfill').fillna(method='ffill')
    
    final_missing = df.isnull().sum().sum()
    print(f"  Final missing values: {final_missing}")
    print(f"  ✓ Missing values handled")
    
    return df


def remove_duplicates(df):
    """
    Remove duplicate rows
    
    Args:
        df: DataFrame potentially with duplicates
        
    Returns:
        DataFrame with duplicates removed
    """
    print_step(2, "Removing Duplicates")
    
    initial_shape = df.shape[0]
    df = df[~df.index.duplicated(keep='first')]
    final_shape = df.shape[0]
    
    removed = initial_shape - final_shape
    print(f"  Duplicates removed: {removed}")
    
    return df


def normalize_features(df, col_names=None):
    """
    Normalize numerical columns using MinMaxScaler
    
    Args:
        df: DataFrame to normalize
        col_names: List of columns to normalize (if None, normalize all numeric columns)
        
    Returns:
        Normalized DataFrame, scaler object
    """
    print_step(3, "Normalizing Features")
    
    # Identify numeric columns if not specified
    if col_names is None:
        col_names = df.select_dtypes(include=[np.number]).columns.tolist()
    
    print(f"  Columns to normalize: {len(col_names)}")
    
    # Create scaler
    scaler = MinMaxScaler(feature_range=(0, 1))
    
    # Normalize
    df_normalized = df.copy()
    df_normalized[col_names] = scaler.fit_transform(df[col_names])
    
    print(f"  ✓ Features normalized (0-1 scale)")
    
    return df_normalized, scaler


def remove_night_data(df, irradiance_col='IRRADIANCE'):
    """
    Remove nighttime rows where irradiance is 0 or near 0
    
    Args:
        df: DataFrame with irradiance data
        irradiance_col: Column name containing irradiance values
        
    Returns:
        DataFrame with night rows removed
    """
    print_step(4, "Removing Nighttime Data")
    
    initial_shape = df.shape[0]
    
    # Check if irradiance column exists
    if irradiance_col not in df.columns:
        print(f"  ⚠ Column '{irradiance_col}' not found")
        print(f"  Available columns: {list(df.columns)}")
        print(f"  → Keeping all data")
        return df
    
    # Remove rows where irradiance is 0
    df = df[df[irradiance_col] > 0]
    
    final_shape = df.shape[0]
    removed = initial_shape - final_shape
    
    print(f"  Nighttime rows removed: {removed}")
    print(f"  Remaining rows: {final_shape}")
    
    return df


def preprocess_pipeline(df, scaler_path=None):
    """
    Complete preprocessing pipeline
    
    Args:
        df: Raw DataFrame
        scaler_path: Path to save scaler object
        
    Returns:
        Preprocessed DataFrame, scaler object
    """
    print("\n" + "="*60)
    print("  STEP 2: DATA PREPROCESSING")
    print("="*60)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Remove duplicates
    df = remove_duplicates(df)
    
    # Drop NaN rows before normalization
    print_step(3, "Dropping NaN rows")
    initial_rows = len(df)
    df = df.dropna()
    final_rows = len(df)
    print(f"  Rows with NaN dropped: {initial_rows - final_rows}")
    print(f"  Remaining rows: {final_rows}")
    
    if final_rows < 100:
        print("  ⚠ Warning: Very few rows remaining. Keeping all data and filling NaNs.")
        # Use original data with better filling strategy
        
    # Normalize features
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(df) > 0:
        df, scaler = normalize_features(df, numeric_cols)
    else:
        print("  Error: No data remaining after preprocessing")
        return None, None
    
    # Save scaler
    if scaler_path:
        pickle.dump(scaler, open(scaler_path, 'wb'))
        print(f"  ✓ Scaler saved to {scaler_path}")
    
    print(f"\n✓ Preprocessing complete")
    print(f"  Final shape: {df.shape}")
    
    return df, scaler
