"""
Utility functions for solar power forecasting project
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path


def create_directories():
    """Create necessary directories if they don't exist"""
    dirs = ['data', 'models', 'plots']
    for dir_name in dirs:
        os.makedirs(dir_name, exist_ok=True)
    print("✓ Directories created successfully")


def get_project_root():
    """Get the root directory of the project"""
    return Path(__file__).parent


def get_data_path(filename):
    """Get the full path for a data file"""
    return os.path.join(get_project_root(), 'data', filename)


def get_model_path(filename):
    """Get the full path for a model file"""
    return os.path.join(get_project_root(), 'models', filename)


def get_plot_path(filename):
    """Get the full path for a plot file"""
    return os.path.join(get_project_root(), 'plots', filename)


def print_section(title):
    """Print a formatted section title"""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)


def print_step(step_num, description):
    """Print a formatted step"""
    print(f"\n[Step {step_num}] {description}...")


def validate_dataframe(df, name):
    """Validate and print dataframe info"""
    print(f"\n{name} Info:")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Missing values: {df.isnull().sum().sum()}")
    print(f"  Date range: {df.index.min()} to {df.index.max()}")
    return df


def calculate_metrics(y_true, y_pred):
    """Calculate evaluation metrics"""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # MAPE (Mean Absolute Percentage Error)
    # Avoid division by zero
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2,
        'MAPE': mape
    }


def print_metrics(metrics, dataset_name):
    """Print metrics in formatted way"""
    print(f"\n{dataset_name} Metrics:")
    print(f"  MAE:   {metrics['MAE']:.4f}")
    print(f"  RMSE:  {metrics['RMSE']:.4f}")
    print(f"  R²:    {metrics['R2']:.4f}")
    print(f"  MAPE:  {metrics['MAPE']:.2f}%")
