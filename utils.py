"""
Utility functions for solar power forecasting project
Enhanced version with comprehensive helpers
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path


def create_directories():
    """Create necessary directories if they don't exist"""
    dirs = ['data', 'models', 'plots', 'plots/data_analysis', 'plots/model_performance',
            'plots/feature_analysis', 'plots/data_leakage', 'plots/residuals',
            'plots/advanced', 'reports']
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
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_step(step_num, description):
    """Print a formatted step"""
    print(f"\n  [Step {step_num}] {description}...")


def validate_dataframe(df, name):
    """Validate and print dataframe info"""
    print(f"\n  {name} Info:")
    print(f"    Shape: {df.shape}")
    print(f"    Columns: {list(df.columns)}")
    print(f"    Missing values: {df.isnull().sum().sum()}")
    if hasattr(df.index, 'min') and hasattr(df.index, 'max'):
        try:
            print(f"    Date range: {df.index.min()} to {df.index.max()}")
        except:
            pass
    return df


def calculate_metrics(y_true, y_pred):
    """Calculate comprehensive evaluation metrics"""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true_flat = np.array(y_true).flatten()
    y_pred_flat = np.array(y_pred).flatten()

    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    mse = mean_squared_error(y_true_flat, y_pred_flat)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true_flat, y_pred_flat)

    # MAPE (avoid division by zero)
    mask = y_true_flat != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true_flat[mask] - y_pred_flat[mask]) / y_true_flat[mask])) * 100
    else:
        mape = float('inf')

    # Normalized RMSE
    y_range = y_true_flat.max() - y_true_flat.min()
    nrmse = (rmse / y_range * 100) if y_range > 0 else float('inf')

    # Explained variance
    from sklearn.metrics import explained_variance_score
    evs = explained_variance_score(y_true_flat, y_pred_flat)

    # Max error
    max_err = np.max(np.abs(y_true_flat - y_pred_flat))

    # Median Absolute Error
    med_ae = np.median(np.abs(y_true_flat - y_pred_flat))

    return {
        'MAE': mae,
        'RMSE': rmse,
        'MSE': mse,
        'R2': r2,
        'MAPE': mape,
        'NRMSE': nrmse,
        'EVS': evs,
        'MaxError': max_err,
        'MedianAE': med_ae
    }


def print_metrics(metrics, dataset_name):
    """Print metrics in formatted way"""
    print(f"\n  {dataset_name} Metrics:")
    print(f"    MAE:            {metrics['MAE']:.6f}")
    print(f"    RMSE:           {metrics['RMSE']:.6f}")
    print(f"    R²:             {metrics['R2']:.6f}")
    print(f"    MAPE:           {metrics['MAPE']:.2f}%")
    print(f"    NRMSE:          {metrics['NRMSE']:.2f}%")
    print(f"    Explained Var:  {metrics['EVS']:.6f}")
    print(f"    Max Error:      {metrics['MaxError']:.6f}")
    print(f"    Median AE:      {metrics['MedianAE']:.6f}")
