"""
Feature engineering module
Creates lag features, rolling means, and derived features
"""

import pandas as pd
import numpy as np
from utils import print_step


def create_lag_features(df, target_col='AC_POWER', lag_hours=1):
    """
    Create lag features (previous hour's values)
    
    Args:
        df: DataFrame with target column
        target_col: Column name to create lags for
        lag_hours: Number of hours to lag
        
    Returns:
        DataFrame with lag features
    """
    print_step(1, "Creating Lag Features")
    
    df = df.copy()
    
    for i in range(1, lag_hours + 1):
        df[f'{target_col}_LAG_{i}H'] = df[target_col].shift(i)
    
    print(f"  ✓ Created {lag_hours} lag features for {target_col}")
    print(f"  Features: {[col for col in df.columns if 'LAG' in col]}")
    
    return df


def create_rolling_features(df, target_col='AC_POWER', window=3):
    """
    Create rolling mean features
    
    Args:
        df: DataFrame with target column
        target_col: Column name to create rolling features for
        window: Rolling window size (hours)
        
    Returns:
        DataFrame with rolling features
    """
    print_step(2, "Creating Rolling Features")
    
    df = df.copy()
    
    df[f'{target_col}_ROLLING_MEAN_{window}H'] = df[target_col].rolling(
        window=window, 
        min_periods=1
    ).mean()
    
    df[f'{target_col}_ROLLING_STD_{window}H'] = df[target_col].rolling(
        window=window, 
        min_periods=1
    ).std()
    
    print(f"  ✓ Created rolling mean and std (window={window}h)")
    print(f"  Features added: 2")
    
    return df


def create_time_based_features(df):
    """
    Create time-based features from datetime index
    
    Args:
        df: DataFrame with datetime index
        
    Returns:
        DataFrame with time-based features
    """
    print_step(3, "Creating Time-Based Features")
    
    df = df.copy()
    
    # Extract time features
    df['HOUR'] = df.index.hour
    df['DAY_OF_WEEK'] = df.index.dayofweek
    df['MONTH'] = df.index.month
    df['DAY_OF_YEAR'] = df.index.dayofyear
    
    # Create cyclical features for hour (sine/cosine transformation)
    df['HOUR_SIN'] = np.sin(2 * np.pi * df['HOUR'] / 24)
    df['HOUR_COS'] = np.cos(2 * np.pi * df['HOUR'] / 24)
    
    # Cyclical features for month
    df['MONTH_SIN'] = np.sin(2 * np.pi * df['MONTH'] / 12)
    df['MONTH_COS'] = np.cos(2 * np.pi * df['MONTH'] / 12)
    
    print(f"  ✓ Created time-based features")
    print(f"  Features added: 8 (HOUR, DAY_OF_WEEK, MONTH, DAY_OF_YEAR, HOUR_SIN, HOUR_COS, MONTH_SIN, MONTH_COS)")
    
    return df


def feature_engineering_pipeline(df, target_col='AC_POWER'):
    """
    Complete feature engineering pipeline
    
    Args:
        df: Preprocessed DataFrame
        target_col: Target column name
        
    Returns:
        DataFrame with engineered features
    """
    print("\n" + "="*60)
    print("  STEP 3: FEATURE ENGINEERING")
    print("="*60)
    
    # Create lag features
    df = create_lag_features(df, target_col=target_col, lag_hours=1)
    
    # Create rolling features
    df = create_rolling_features(df, target_col=target_col, window=3)
    
    # Create time-based features
    df = create_time_based_features(df)
    
    # Drop NaN rows created by lag and rolling features
    initial_shape = df.shape[0]
    df = df.dropna()
    final_shape = df.shape[0]
    
    print(f"\n  Rows with NaN dropped: {initial_shape - final_shape}")
    print(f"  Final shape: {df.shape}")
    print(f"\n✓ Feature engineering complete")
    
    return df
