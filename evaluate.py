"""
Model evaluation and visualization module
Calculates metrics and creates plots
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from utils import print_step, print_section, calculate_metrics, print_metrics, get_plot_path


def evaluate_model(model, X_test, y_test, dataset_name="Test"):
    """
    Evaluate model on test data
    
    Args:
        model: Trained Keras model
        X_test: Test features
        y_test: Test targets
        dataset_name: Name of dataset for printing
        
    Returns:
        Predictions and metrics dictionary
    """
    print_step(1, f"Evaluating Model on {dataset_name} Set")
    
    y_pred = model.predict(X_test, verbose=0)
    
    metrics = calculate_metrics(y_test, y_pred)
    print_metrics(metrics, dataset_name)
    
    return y_pred, metrics


def plot_training_history(history):
    """
    Plot training vs validation loss
    
    Args:
        history: Training history object from model.fit()
    """
    print_step(2, "Plotting Training History")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=11)
    axes[0].set_ylabel('Loss (MSE)', fontsize=11)
    axes[0].set_title('Model Loss: Training vs Validation', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # MAE plot
    axes[1].plot(history.history['mae'], label='Training MAE', linewidth=2)
    axes[1].plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=11)
    axes[1].set_ylabel('MAE', fontsize=11)
    axes[1].set_title('Model MAE: Training vs Validation', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(get_plot_path('01_training_history.png'), dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved to {get_plot_path('01_training_history.png')}")
    plt.close()


def plot_actual_vs_predicted(y_actual, y_pred, dates, dataset_name="Test"):
    """
    Plot actual vs predicted power
    
    Args:
        y_actual: Actual values
        y_pred: Predicted values
        dates: Corresponding dates
        dataset_name: Name of dataset
    """
    print_step(3, f"Plotting Actual vs Predicted ({dataset_name})")
    
    fig, ax = plt.subplots(figsize=(15, 6))
    
    # Plot
    x_range = np.arange(len(y_actual))
    ax.plot(x_range, y_actual, label='Actual Power', linewidth=2, marker='o', 
            markersize=3, alpha=0.7)
    ax.plot(x_range, y_pred, label='Predicted Power', linewidth=2, marker='s', 
            markersize=3, alpha=0.7)
    
    ax.set_xlabel('Time Index', fontsize=11)
    ax.set_ylabel('AC Power (Normalized)', fontsize=11)
    ax.set_title(f'Actual vs Predicted AC Power - {dataset_name} Set', 
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(get_plot_path(f'02_actual_vs_predicted_{dataset_name.lower()}.png'), 
                dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved to {get_plot_path(f'02_actual_vs_predicted_{dataset_name.lower()}.png')}")
    plt.close()


def plot_error_distribution(y_actual, y_pred, dataset_name="Test"):
    """
    Plot error distribution histogram
    
    Args:
        y_actual: Actual values
        y_pred: Predicted values
        dataset_name: Name of dataset
    """
    print_step(4, f"Plotting Error Distribution ({dataset_name})")
    
    errors = y_actual.flatten() - y_pred.flatten()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(errors, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    axes[0].axvline(x=np.mean(errors), color='green', linestyle='--', linewidth=2, 
                    label=f'Mean Error: {np.mean(errors):.4f}')
    axes[0].set_xlabel('Prediction Error (Normalized)', fontsize=11)
    axes[0].set_ylabel('Frequency', fontsize=11)
    axes[0].set_title(f'Error Distribution - {dataset_name} Set', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Q-Q Plot equivalent (sorted error distribution)
    sorted_errors = np.sort(errors)
    axes[1].plot(sorted_errors, linewidth=2, marker='o', markersize=3, alpha=0.7)
    axes[1].axhline(y=0, color='red', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Sample Index', fontsize=11)
    axes[1].set_ylabel('Error Value', fontsize=11)
    axes[1].set_title(f'Error Values Sorted - {dataset_name} Set', fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(get_plot_path(f'03_error_distribution_{dataset_name.lower()}.png'), 
                dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved to {get_plot_path(f'03_error_distribution_{dataset_name.lower()}.png')}")
    plt.close()


def plot_metrics_comparison(val_metrics, test_metrics):
    """
    Plot metrics comparison between validation and test sets
    
    Args:
        val_metrics: Validation metrics dictionary
        test_metrics: Test metrics dictionary
    """
    print_step(5, "Plotting Metrics Comparison")
    
    metrics_names = list(val_metrics.keys())
    val_values = list(val_metrics.values())
    test_values = list(test_metrics.values())
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars1 = ax.bar(x - width/2, val_values, width, label='Validation', alpha=0.8)
    bars2 = ax.bar(x + width/2, test_values, width, label='Test', alpha=0.8)
    
    ax.set_xlabel('Metrics', fontsize=11)
    ax.set_ylabel('Value', fontsize=11)
    ax.set_title('Model Performance: Validation vs Test', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(get_plot_path('04_metrics_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved to {get_plot_path('04_metrics_comparison.png')}")
    plt.close()


def create_results_csv(y_test, y_pred, dates_test, scaler=None, target_col='AC_POWER'):
    """
    Create CSV with predictions and actual values
    
    Args:
        y_test: Actual values
        y_pred: Predicted values
        dates_test: Dates for test samples
        scaler: MinMaxScaler object (for denormalization)
        target_col: Target column name
        
    Returns:
        DataFrame with results
    """
    print_step(6, "Creating Results CSV")
    
    results_df = pd.DataFrame({
        'DateTime': dates_test,
        'Actual_Power': y_test.flatten(),
        'Predicted_Power': y_pred.flatten(),
        'Error': y_test.flatten() - y_pred.flatten(),
        'Absolute_Error': np.abs(y_test.flatten() - y_pred.flatten())
    })
    
    # Denormalize if scaler provided
    if scaler is not None:
        try:
            results_df['Actual_Power_Original'] = scaler.inverse_transform(
                results_df[['Actual_Power']]
            )
            results_df['Predicted_Power_Original'] = scaler.inverse_transform(
                results_df[['Predicted_Power']]
            )
        except Exception as e:
            print(f"  Note: Could not denormalize values ({e})")
    
    # Save CSV
    results_df.to_csv(get_plot_path('../prediction_results.csv'), index=False)
    print(f"  ✓ Saved to {get_plot_path('../prediction_results.csv')}")
    
    return results_df


def evaluate_pipeline(model, dataset, history, scaler=None):
    """
    Complete evaluation pipeline
    
    Args:
        model: Trained model
        dataset: Dataset dictionary
        history: Training history
        scaler: MinMaxScaler object (optional)
        
    Returns:
        Dictionary with all results
    """
    print("\n" + "="*60)
    print("  STEP 7: MODEL EVALUATION & VISUALIZATION")
    print("="*60)
    
    # Evaluate on validation set
    y_val_pred, val_metrics = evaluate_model(
        model, 
        dataset['X_val'], 
        dataset['y_val'], 
        "Validation"
    )
    
    # Evaluate on test set
    y_test_pred, test_metrics = evaluate_model(
        model, 
        dataset['X_test'], 
        dataset['y_test'], 
        "Test"
    )
    
    # Create plots
    print("\n" + "-"*60)
    print("Creating Visualizations...")
    print("-"*60)
    
    plot_training_history(history)
    plot_actual_vs_predicted(dataset['y_val'], y_val_pred, dataset['dates_val'], "Validation")
    plot_actual_vs_predicted(dataset['y_test'], y_test_pred, dataset['dates_test'], "Test")
    plot_error_distribution(dataset['y_val'], y_val_pred, "Validation")
    plot_error_distribution(dataset['y_test'], y_test_pred, "Test")
    plot_metrics_comparison(val_metrics, test_metrics)
    
    results_df = create_results_csv(
        dataset['y_test'], 
        y_test_pred, 
        dataset['dates_test'],
        scaler
    )
    
    print(f"\n✓ Evaluation complete")
    
    results = {
        'val_metrics': val_metrics,
        'test_metrics': test_metrics,
        'y_val_pred': y_val_pred,
        'y_test_pred': y_test_pred,
        'results_df': results_df
    }
    
    return results
