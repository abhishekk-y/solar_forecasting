"""
Enhanced Feature Engineering — Maximum Feature Set
Creates 50+ features from weather, power, and temporal data
ALL rolling features use shift(1) to prevent leaking current values
"""

import pandas as pd
import numpy as np
from utils import print_step


def create_lag_features(df, target_col='AC_POWER', max_lag=6):
    """Lag features for target and key sensor readings"""
    print_step(1, f"Creating Lag Features")
    df = df.copy()
    
    # Target lags
    for lag in [1, 2, 3, 4, 6]:
        if lag <= max_lag:
            df[f'{target_col}_LAG_{lag}'] = df[target_col].shift(lag)
    
    # DC_POWER lags
    if 'DC_POWER' in df.columns:
        for lag in [1, 2, 3]:
            df[f'DC_POWER_LAG_{lag}'] = df['DC_POWER'].shift(lag)
    
    # IRRADIATION lags
    if 'IRRADIATION' in df.columns:
        for lag in [1, 2, 3]:
            df[f'IRRADIATION_LAG_{lag}'] = df['IRRADIATION'].shift(lag)
    
    # Temperature lags
    if 'MODULE_TEMPERATURE' in df.columns:
        df['MODULE_TEMP_LAG_1'] = df['MODULE_TEMPERATURE'].shift(1)
    
    lag_cols = [c for c in df.columns if 'LAG' in c]
    print(f"    ✓ Created {len(lag_cols)} lag features")
    return df


def create_rolling_features(df, target_col='AC_POWER'):
    """Rolling statistics — ALL shift-protected"""
    print_step(2, "Creating Rolling Features (leak-safe)")
    df = df.copy()
    
    shifted = df[target_col].shift(1)
    
    for w in [3, 6, 12]:
        df[f'{target_col}_RMEAN_{w}'] = shifted.rolling(w, min_periods=1).mean()
        df[f'{target_col}_RSTD_{w}'] = shifted.rolling(w, min_periods=1).std().fillna(0)
        df[f'{target_col}_RMAX_{w}'] = shifted.rolling(w, min_periods=1).max()
        df[f'{target_col}_RMIN_{w}'] = shifted.rolling(w, min_periods=1).min()
    
    # IRRADIATION rolling
    if 'IRRADIATION' in df.columns:
        shifted_irr = df['IRRADIATION'].shift(1)
        for w in [3, 6]:
            df[f'IRRADIATION_RMEAN_{w}'] = shifted_irr.rolling(w, min_periods=1).mean()
            df[f'IRRADIATION_RSTD_{w}'] = shifted_irr.rolling(w, min_periods=1).std().fillna(0)
    
    # DC_POWER rolling
    if 'DC_POWER' in df.columns:
        shifted_dc = df['DC_POWER'].shift(1)
        for w in [3, 6]:
            df[f'DC_POWER_RMEAN_{w}'] = shifted_dc.rolling(w, min_periods=1).mean()
    
    rolling_cols = [c for c in df.columns if any(x in c for x in ['RMEAN', 'RSTD', 'RMAX', 'RMIN'])]
    print(f"    ✓ Created {len(rolling_cols)} rolling features (shift-protected)")
    return df


def create_time_features(df):
    """Cyclical time features"""
    print_step(3, "Creating Time Features")
    df = df.copy()
    
    df['HOUR'] = df.index.hour
    df['MINUTE'] = df.index.minute
    df['DAY_OF_WEEK'] = df.index.dayofweek
    df['MONTH'] = df.index.month
    df['DAY_OF_YEAR'] = df.index.dayofyear
    
    # Cyclical encoding
    df['HOUR_SIN'] = np.sin(2 * np.pi * df['HOUR'] / 24)
    df['HOUR_COS'] = np.cos(2 * np.pi * df['HOUR'] / 24)
    minutes_total = df['HOUR'] * 60 + df['MINUTE']
    df['TIME_SIN'] = np.sin(2 * np.pi * minutes_total / 1440)
    df['TIME_COS'] = np.cos(2 * np.pi * minutes_total / 1440)
    df['DOW_SIN'] = np.sin(2 * np.pi * df['DAY_OF_WEEK'] / 7)
    df['DOW_COS'] = np.cos(2 * np.pi * df['DAY_OF_WEEK'] / 7)
    df['MONTH_SIN'] = np.sin(2 * np.pi * df['MONTH'] / 12)
    df['MONTH_COS'] = np.cos(2 * np.pi * df['MONTH'] / 12)
    df['DOY_SIN'] = np.sin(2 * np.pi * df['DAY_OF_YEAR'] / 365)
    df['DOY_COS'] = np.cos(2 * np.pi * df['DAY_OF_YEAR'] / 365)
    
    # Solar proxy
    df['SOLAR_PROXY'] = np.maximum(0, 1 - ((df['HOUR'] + df['MINUTE']/60 - 12) / 6) ** 2)
    df['IS_PEAK'] = ((df['HOUR'] >= 9) & (df['HOUR'] <= 15)).astype(int)
    
    print(f"    ✓ Created time features")
    return df


def create_interaction_features(df):
    """Physics-informed interaction features"""
    print_step(4, "Creating Interaction Features")
    df = df.copy()
    n = 0
    
    # Inverter efficiency: AC/DC ratio
    if 'DC_POWER' in df.columns and 'AC_POWER' in df.columns:
        dc_safe = df['DC_POWER'].replace(0, np.nan)
        df['INVERTER_EFF'] = (df['AC_POWER'] / dc_safe).fillna(0)
        n += 1
    
    # Temperature differential (heat gain by module)
    if 'MODULE_TEMPERATURE' in df.columns and 'AMBIENT_TEMPERATURE' in df.columns:
        df['TEMP_DIFF'] = df['MODULE_TEMPERATURE'] - df['AMBIENT_TEMPERATURE']
        n += 1
        
        # Temperature × Irradiation (heat loading under sun)  
        if 'IRRADIATION' in df.columns:
            df['TEMP_IRR'] = df['AMBIENT_TEMPERATURE'] * df['IRRADIATION']
            df['MODULE_IRR'] = df['MODULE_TEMPERATURE'] * df['IRRADIATION']
            n += 2
    
    # Irradiation non-linear effects
    if 'IRRADIATION' in df.columns:
        df['IRR_SQ'] = df['IRRADIATION'] ** 2
        df['IRR_SQRT'] = np.sqrt(df['IRRADIATION'])
        n += 2
    
    # Power change rate
    if 'AC_POWER' in df.columns:
        df['POWER_CHANGE'] = df['AC_POWER'].diff().fillna(0)
        df['POWER_CHANGE_ABS'] = df['POWER_CHANGE'].abs()
        n += 2
    
    # Yield change
    if 'DAILY_YIELD' in df.columns:
        df['YIELD_CHANGE'] = df['DAILY_YIELD'].diff().fillna(0)
        n += 1
    
    # DC power change
    if 'DC_POWER' in df.columns:
        df['DC_CHANGE'] = df['DC_POWER'].diff().fillna(0)
        n += 1
    
    print(f"    ✓ Created {n} interaction features")
    return df


def create_diff_features(df, target_col='AC_POWER'):
    """Differencing for stationarity"""
    print_step(5, "Creating Differencing Features")
    df = df.copy()
    df[f'{target_col}_DIFF_1'] = df[target_col].diff().fillna(0)
    df[f'{target_col}_DIFF_2'] = df[f'{target_col}_DIFF_1'].diff().fillna(0)
    print(f"    ✓ Created differencing features")
    return df


def feature_engineering_pipeline(df, target_col='AC_POWER'):
    """Complete feature engineering pipeline"""
    print("\n" + "=" * 70)
    print("  STEP 3: FEATURE ENGINEERING")
    print("=" * 70)
    
    initial_cols = len(df.columns)
    
    df = create_lag_features(df, target_col=target_col)
    df = create_rolling_features(df, target_col=target_col)
    df = create_time_features(df)
    df = create_interaction_features(df)
    df = create_diff_features(df, target_col=target_col)
    
    initial_rows = df.shape[0]
    df = df.dropna()
    
    print(f"\n  Features: {initial_cols} → {len(df.columns)} (+{len(df.columns)-initial_cols})")
    print(f"  Rows: {initial_rows} → {len(df)} (dropped {initial_rows-len(df)} from lags)")
    print(f"  ✓ Feature engineering complete")
    
    return df
