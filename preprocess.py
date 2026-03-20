"""
Enhanced Preprocessing — Keep maximum data, proper cleaning
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
import pickle
from utils import print_step


def handle_missing_values(df):
    print_step(1, "Handling Missing Values")
    initial = df.isnull().sum().sum()
    df = df.interpolate(method='linear', limit_direction='both')
    df = df.bfill().ffill()
    print(f"    {initial} → {df.isnull().sum().sum()} missing values")
    return df


def remove_duplicates(df):
    print_step(2, "Removing Duplicates")
    initial = len(df)
    df = df[~df.index.duplicated(keep='first')]
    print(f"    Removed {initial - len(df)} duplicates")
    return df


def remove_outliers(df, columns, factor=3.0):
    print_step(3, f"Removing Outliers (IQR, factor={factor})")
    initial = len(df)
    mask = pd.Series(True, index=df.index)
    for col in columns:
        if col in df.columns:
            Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            IQR = Q3 - Q1
            mask = mask & (df[col] >= Q1 - factor*IQR) & (df[col] <= Q3 + factor*IQR)
    df = df[mask]
    print(f"    Removed {initial - len(df)} outliers, remaining: {len(df)}")
    return df


def preprocess_pipeline(df, remove_night=False):
    """
    Preprocessing — keeps ALL data for maximum training samples.
    Night data kept since irradiation=0 is a valid signal.
    """
    print("\n" + "=" * 70)
    print("  STEP 2: DATA PREPROCESSING")
    print("=" * 70)
    
    print(f"\n  Input: {df.shape}")
    
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    
    # Only remove extreme outliers
    power_cols = [c for c in ['AC_POWER', 'DC_POWER'] if c in df.columns]
    if power_cols:
        df = remove_outliers(df, power_cols, factor=4.0)
    
    # Drop remaining NaN
    print_step(4, "Final cleanup")
    initial = len(df)
    df = df.dropna()
    print(f"    Dropped {initial - len(df)} NaN rows")
    
    print(f"\n  ✓ Preprocessing complete: {df.shape}")
    return df
