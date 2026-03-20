"""
Enhanced Time Series Dataset Creation Module
Creates sliding window dataset with PROPER train/val/test split
and normalization ONLY fitted on training data (no data leakage)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
import pickle
from utils import print_step


def create_time_series_data(data_array, target_index, lookback, dates_index):
    """
    Create sliding window time series data.
    
    Args:
        data_array: numpy array of features
        target_index: column index of target variable
        lookback: number of past time steps
        dates_index: datetime index for tracking dates
    
    Returns:
        X, y, dates arrays
    """
    X, y, dates = [], [], []
    
    for i in range(len(data_array) - lookback):
        X.append(data_array[i:i + lookback, :])
        y.append(data_array[i + lookback, target_index])
        dates.append(dates_index[i + lookback])
    
    return np.array(X), np.array(y).reshape(-1, 1), dates


def create_dataset(df, target_col='AC_POWER', lookback_hours=24,
                   train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Complete dataset creation pipeline with LEAK-FREE normalization.
    
    CRITICAL DESIGN:
    1. Split data chronologically FIRST (before normalization)
    2. Fit scaler on TRAINING data only
    3. Transform val/test using training scaler
    4. Create sliding windows AFTER normalization
    
    This ensures NO information from val/test leaks into training.
    """
    print("\n" + "=" * 70)
    print("  STEP 4: DATASET CREATION (Leak-Free)")
    print("=" * 70)
    
    # Validate ratios
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, \
        "Ratios must sum to 1"
    
    # ===== STEP 1: Chronological split BEFORE normalization =====
    print_step(1, "Chronological Train/Val/Test Split (BEFORE normalization)")
    
    n_samples = len(df)
    train_end = int(n_samples * train_ratio)
    val_end = int(n_samples * (train_ratio + val_ratio))
    
    df_train = df.iloc[:train_end].copy()
    df_val = df.iloc[train_end:val_end].copy()
    df_test = df.iloc[val_end:].copy()
    
    print(f"    Train: {len(df_train)} samples ({train_ratio*100:.0f}%)")
    print(f"    Val:   {len(df_val)} samples ({val_ratio*100:.0f}%)")
    print(f"    Test:  {len(df_test)} samples ({test_ratio*100:.0f}%)")
    
    # ===== STEP 2: Fit scaler on TRAINING data only =====
    print_step(2, "Fitting Scaler on Training Data Only (Leak Prevention)")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    scaler = RobustScaler()
    scaler.fit(df_train[numeric_cols])
    
    # Transform all splits using TRAINING scaler
    df_train_scaled = df_train.copy()
    df_val_scaled = df_val.copy()
    df_test_scaled = df_test.copy()
    
    df_train_scaled[numeric_cols] = scaler.transform(df_train[numeric_cols])
    df_val_scaled[numeric_cols] = scaler.transform(df_val[numeric_cols])
    df_test_scaled[numeric_cols] = scaler.transform(df_test[numeric_cols])
    
    print(f"    ✓ Scaler fitted on training data only")
    print(f"    ✓ Val/Test transformed with training scaler (no leakage)")
    
    # Save scaler
    scaler_path = 'models/scaler.pkl'
    pickle.dump(scaler, open(scaler_path, 'wb'))
    print(f"    ✓ Scaler saved to {scaler_path}")
    
    # ===== STEP 3: Create sliding windows =====
    print_step(3, f"Creating Sliding Windows (lookback={lookback_hours})")
    
    target_index = list(df.columns).index(target_col)
    
    # Training windows
    X_train, y_train, dates_train = create_time_series_data(
        df_train_scaled.values, target_index, lookback_hours, df_train_scaled.index
    )
    
    # Validation windows
    X_val, y_val, dates_val = create_time_series_data(
        df_val_scaled.values, target_index, lookback_hours, df_val_scaled.index
    )
    
    # Test windows
    X_test, y_test, dates_test = create_time_series_data(
        df_test_scaled.values, target_index, lookback_hours, df_test_scaled.index
    )
    
    print(f"\n    Dataset Shapes:")
    print(f"    X_train: {X_train.shape}")
    print(f"    X_val:   {X_val.shape}")
    print(f"    X_test:  {X_test.shape}")
    print(f"    Features per timestep: {X_train.shape[2]}")
    
    dataset = {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test,
        'dates_train': dates_train,
        'dates_val': dates_val,
        'dates_test': dates_test,
        'feature_names': df.columns.tolist(),
        'target_index': target_index,
        'scaler': scaler,
        'numeric_cols': numeric_cols,
    }
    
    print(f"\n  ✓ Dataset creation complete (leak-free)")
    
    return dataset
