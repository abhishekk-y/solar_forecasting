"""
Main entry point for the solar power forecasting project
Orchestrates the complete pipeline: load → preprocess → engineer → train → evaluate
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from pathlib import Path

# Import all modules
from utils import create_directories, print_section, print_step
from data_loader import load_all_data
from preprocess import preprocess_pipeline
from feature_engineering import feature_engineering_pipeline
from dataset import create_dataset
from model import build_and_compile_model
from train import train_pipeline
from evaluate import evaluate_pipeline


def main():
    """
    Main execution function
    Complete solar power forecasting pipeline
    """
    
    print_section("SOLAR POWER GENERATION FORECASTING")
    print("Hybrid CNN-LSTM Model for India (Hourly Predictions)")
    
    # Create necessary directories
    create_directories()
    
    # ============================================================================
    # STEP 1: LOAD DATA
    # ============================================================================
    
    # Define data paths
    # Update these paths to your actual data locations
    kaggle_gen_path = 'data/Plant_1_Generation_Data.csv'
    kaggle_weather_path = 'data/Plant_1_Weather_Sensor_Data.csv'
    nasa_weather_path = 'data/nasa_weather_data.csv'  # Optional
    temperature_path = 'data/temperature.csv'  # Optional
    rainfall_path = 'data/daily-rainfall-at-state-level.csv'  # Optional
    
    # Check if files exist
    if not os.path.exists(kaggle_gen_path):
        print(f"\n⚠ Error: Generation data not found at {kaggle_gen_path}")
        print(f"Please download from: https://www.kaggle.com/datasets/anikannal/solar-power-generation-data")
        sys.exit(1)
    
    if not os.path.exists(kaggle_weather_path):
        print(f"\n⚠ Error: Weather data not found at {kaggle_weather_path}")
        sys.exit(1)
    
    # Load all data (including optional temperature and rainfall data)
    df = load_all_data(kaggle_gen_path, kaggle_weather_path, nasa_weather_path,
                      temperature_path, rainfall_path)
    
    # Select core generation columns (weather data has too many NaNs)
    # Focus on AC_POWER (target) and DC_POWER (feature)
    core_cols = ['AC_POWER', 'DC_POWER', 'DAILY_YIELD', 'TOTAL_YIELD']
    selected_cols = [col for col in core_cols if col in df.columns]
    
    # Drop rows with zero or NaN AC_POWER (no generation)
    df = df[selected_cols].copy()
    df = df[(df['AC_POWER'] > 0) | (df['AC_POWER'] == 0)]  # Keep all for now
    df = df.dropna(subset=['AC_POWER', 'DC_POWER'], how='all')  # Drop if both AC and DC are NaN
    df = df.fillna(method='bfill').fillna(method='ffill').fillna(0)  # Fill remaining NaNs
    
    print(f"  Rows with data: {len(df)}")
    print(f"  Using columns: {list(df.columns)}")
    
    # ============================================================================
    # STEP 2: PREPROCESSING
    # ============================================================================
    
    scaler_path = 'models/scaler.pkl'
    df_preprocessed, scaler = preprocess_pipeline(df, scaler_path)
    
    # ============================================================================
    # STEP 3: FEATURE ENGINEERING
    # ============================================================================
    
    df_engineered = feature_engineering_pipeline(df_preprocessed, target_col='AC_POWER')
    
    # ============================================================================
    # STEP 4: CREATE DATASET
    # ============================================================================
    
    dataset = create_dataset(
        df_engineered,
        target_col='AC_POWER',
        lookback_hours=24,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15
    )
    
    # ============================================================================
    # STEP 5: BUILD MODEL
    # ============================================================================
    
    input_shape = (dataset['X_train'].shape[1], dataset['X_train'].shape[2])
    model = build_and_compile_model(input_shape, learning_rate=0.001)
    
    # ============================================================================
    # STEP 6: TRAIN MODEL
    # ============================================================================
    
    history = train_pipeline(
        model,
        dataset,
        epochs=30,
        batch_size=32,
        patience=5
    )
    
    # ============================================================================
    # STEP 7: EVALUATE MODEL
    # ============================================================================
    
    results = evaluate_pipeline(model, dataset, history, scaler)
    
    # ============================================================================
    # STEP 8: SAVE MODEL
    # ============================================================================
    
    print_section("SAVING OUTPUTS")
    
    model_path = 'models/solar_forecasting_model.h5'
    model.save(model_path)
    print(f"✓ Model saved to {model_path}")
    
    print(f"\n✓ All outputs saved to 'plots/' and 'models/' directories")
    
    # ============================================================================
    # FINAL SUMMARY
    # ============================================================================
    
    print_section("PROJECT COMPLETE")
    print("\nGenerated Files:")
    print(f"  ✓ Model: models/solar_forecasting_model.h5")
    print(f"  ✓ Scaler: models/scaler.pkl")
    print(f"  ✓ Results CSV: plots/../prediction_results.csv")
    print(f"  ✓ Plots:")
    print(f"    - plots/01_training_history.png")
    print(f"    - plots/02_actual_vs_predicted_validation.png")
    print(f"    - plots/02_actual_vs_predicted_test.png")
    print(f"    - plots/03_error_distribution_validation.png")
    print(f"    - plots/03_error_distribution_test.png")
    print(f"    - plots/04_metrics_comparison.png")
    
    print(f"\nTest Set Performance:")
    print(f"  MAE:   {results['test_metrics']['MAE']:.4f}")
    print(f"  RMSE:  {results['test_metrics']['RMSE']:.4f}")
    print(f"  R²:    {results['test_metrics']['R2']:.4f}")
    print(f"  MAPE:  {results['test_metrics']['MAPE']:.2f}%")
    
    print(f"\n" + "="*60)
    print(f"Thank you for using Solar Power Forecasting Tool!")
    print(f"="*60)
    
    return model, dataset, history, results, scaler


if __name__ == "__main__":
    model, dataset, history, results, scaler = main()
