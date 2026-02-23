"""
Time series dataset creation module
Creates sliding window dataset for model training
"""

import numpy as np
import pandas as pd
from utils import print_step


def create_time_series_data(df, target_col='AC_POWER', lookback_hours=24):
    """
    Create time series dataset with sliding windows
    
    Input: previous lookback_hours features
    Output: next hour AC_POWER
    
    Args:
        df: DataFrame with all features (must be numeric)
        target_col: Target column name
        lookback_hours: Number of past hours to use as input (window size)
        
    Returns:
        X: Input features (samples, lookback_hours, num_features)
        y: Target values (samples, 1)
        dates: Corresponding dates for predictions
    """
    print_step(1, f"Creating Time Series Windows (lookback={lookback_hours}h)")
    
    # Convert to numpy array
    data = df.values
    num_features = data.shape[1]
    
    # Find the index of target column
    target_index = list(df.columns).index(target_col)
    
    X, y, dates = [], [], []
    
    # Create sliding windows
    for i in range(len(data) - lookback_hours):
        X.append(data[i:i + lookback_hours, :])
        y.append(data[i + lookback_hours, target_index])
        dates.append(df.index[i + lookback_hours])
    
    X = np.array(X)
    y = np.array(y).reshape(-1, 1)
    dates = pd.to_datetime(dates)
    
    print(f"  ✓ Time series windows created")
    print(f"  X shape: {X.shape} (samples, timesteps, features)")
    print(f"  y shape: {y.shape}")
    print(f"  Number of features: {num_features}")
    
    return X, y, dates


def train_val_test_split(X, y, dates, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Split data into training, validation, and test sets
    
    Args:
        X: Input features
        y: Target values
        dates: Dates for each sample
        train_ratio: Proportion for training (default 0.7)
        val_ratio: Proportion for validation (default 0.15)
        test_ratio: Proportion for testing (default 0.15)
        
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, dates_train, dates_val, dates_test
    """
    print_step(2, "Splitting Data into Train/Val/Test")
    
    # Validate ratios sum to 1
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, \
        "Train, val, and test ratios must sum to 1"
    
    n_samples = len(X)
    train_size = int(n_samples * train_ratio)
    val_size = int(n_samples * val_ratio)
    
    print(f"  Total samples: {n_samples}")
    print(f"  Train samples: {train_size} ({train_ratio*100:.0f}%)")
    print(f"  Val samples: {val_size} ({val_ratio*100:.0f}%)")
    print(f"  Test samples: {n_samples - train_size - val_size} ({test_ratio*100:.0f}%)")
    
    # Split data chronologically (important for time series!)
    X_train = X[:train_size]
    X_val = X[train_size:train_size + val_size]
    X_test = X[train_size + val_size:]
    
    y_train = y[:train_size]
    y_val = y[train_size:train_size + val_size]
    y_test = y[train_size + val_size:]
    
    dates_train = dates[:train_size]
    dates_val = dates[train_size:train_size + val_size]
    dates_test = dates[train_size + val_size:]
    
    print(f"  ✓ Data split complete")
    
    return X_train, X_val, X_test, y_train, y_val, y_test, dates_train, dates_val, dates_test


def create_dataset(df, target_col='AC_POWER', lookback_hours=24, 
                   train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Complete dataset creation pipeline
    
    Args:
        df: Preprocessed and engineered DataFrame
        target_col: Target column name
        lookback_hours: Number of past hours for input
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        test_ratio: Proportion for testing
        
    Returns:
        Dictionary with train/val/test data and dates
    """
    print("\n" + "="*60)
    print("  STEP 4: TIME SERIES DATASET CREATION")
    print("="*60)
    
    # Create time series windows
    X, y, dates = create_time_series_data(df, target_col, lookback_hours)
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test, \
    dates_train, dates_val, dates_test = train_val_test_split(
        X, y, dates, train_ratio, val_ratio, test_ratio
    )
    
    dataset = {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'dates_train': dates_train,
        'dates_val': dates_val,
        'dates_test': dates_test,
        'feature_names': df.columns.tolist()
    }
    
    print(f"\n✓ Dataset creation complete")
    
    return dataset
