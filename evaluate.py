"""
Enhanced Evaluation & Visualization Module
Generates 20+ comprehensive plots and detailed metrics
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from utils import print_step, print_section, calculate_metrics, print_metrics, get_plot_path
import os

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
FIGSIZE = (14, 6)
DPI = 300


def evaluate_model(model, X, y, name="Test"):
    """Evaluate model and return predictions + metrics"""
    print_step(1, f"Evaluating on {name} Set")
    y_pred = model.predict(X, verbose=0)
    metrics = calculate_metrics(y, y_pred)
    print_metrics(metrics, name)
    return y_pred, metrics


def plot_training_history(history):
    """Plot training curves: loss and MAE"""
    print_step(2, "Plotting Training History")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    epochs = range(1, len(history.history['loss']) + 1)
    
    # Loss
    axes[0].plot(epochs, history.history['loss'], 'b-o', markersize=3, label='Train Loss', linewidth=2)
    axes[0].plot(epochs, history.history['val_loss'], 'r-s', markersize=3, label='Val Loss', linewidth=2)
    best_epoch = np.argmin(history.history['val_loss']) + 1
    best_val = min(history.history['val_loss'])
    axes[0].axvline(x=best_epoch, color='green', linestyle='--', alpha=0.7, label=f'Best: Epoch {best_epoch}')
    axes[0].scatter([best_epoch], [best_val], color='green', s=100, zorder=5, marker='*')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss (Huber)', fontsize=12)
    axes[0].set_title('Training vs Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # MAE
    axes[1].plot(epochs, history.history['mae'], 'b-o', markersize=3, label='Train MAE', linewidth=2)
    axes[1].plot(epochs, history.history['val_mae'], 'r-s', markersize=3, label='Val MAE', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('MAE', fontsize=12)
    axes[1].set_title('Training vs Validation MAE', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(get_plot_path('model_performance/01_training_history.png'), dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Saved training history plot")


def plot_lr_schedule(history):
    """Plot learning rate over epochs"""
    if 'lr' in history.history:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(history.history['lr'], 'g-o', markersize=3, linewidth=2)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        ax.set_yscale('log'); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(get_plot_path('model_performance/02_lr_schedule.png'), dpi=DPI, bbox_inches='tight')
        plt.close()


def plot_actual_vs_predicted(y_actual, y_pred, name="Test"):
    """Plot actual vs predicted time series"""
    print_step(3, f"Plotting Actual vs Predicted ({name})")
    y_a, y_p = y_actual.flatten(), y_pred.flatten()
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    
    # Time series overlay
    x = np.arange(len(y_a))
    axes[0].plot(x, y_a, label='Actual', linewidth=1.5, alpha=0.8, color='#2196F3')
    axes[0].plot(x, y_p, label='Predicted', linewidth=1.5, alpha=0.8, color='#FF5722')
    axes[0].fill_between(x, y_a, y_p, alpha=0.15, color='red', label='Error Region')
    axes[0].set_xlabel('Time Index'); axes[0].set_ylabel('AC Power (Scaled)')
    axes[0].set_title(f'Actual vs Predicted — {name} Set', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10); axes[0].grid(True, alpha=0.3)
    
    # Scatter plot
    axes[1].scatter(y_a, y_p, alpha=0.4, s=15, c='#2196F3', edgecolors='none')
    lims = [min(y_a.min(), y_p.min()), max(y_a.max(), y_p.max())]
    axes[1].plot(lims, lims, 'r--', linewidth=2, label='Perfect Prediction')
    r2 = r2_score(y_a, y_p)
    axes[1].set_xlabel('Actual'); axes[1].set_ylabel('Predicted')
    axes[1].set_title(f'Scatter: Actual vs Predicted (R²={r2:.4f})', fontsize=14, fontweight='bold')
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    axes[1].set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(get_plot_path(f'model_performance/03_actual_vs_pred_{name.lower()}.png'), dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Saved actual vs predicted plot")


def plot_error_distribution(y_actual, y_pred, name="Test"):
    """Plot error distribution and analysis"""
    errors = y_actual.flatten() - y_pred.flatten()
    abs_errors = np.abs(errors)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Histogram
    axes[0, 0].hist(errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue', density=True)
    axes[0, 0].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero')
    axes[0, 0].axvline(np.mean(errors), color='green', linestyle='--', linewidth=2, label=f'Mean={np.mean(errors):.4f}')
    axes[0, 0].set_title(f'Error Distribution — {name}', fontweight='bold')
    axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)
    
    # Box plot
    axes[0, 1].boxplot(errors, vert=True, patch_artist=True,
                       boxprops=dict(facecolor='lightblue', alpha=0.7))
    axes[0, 1].set_title(f'Error Box Plot — {name}', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Cumulative error
    sorted_ae = np.sort(abs_errors)
    cum_pct = np.arange(1, len(sorted_ae) + 1) / len(sorted_ae) * 100
    axes[1, 0].plot(sorted_ae, cum_pct, linewidth=2, color='#FF5722')
    p90 = np.percentile(abs_errors, 90)
    axes[1, 0].axhline(90, color='gray', linestyle='--', alpha=0.5)
    axes[1, 0].axvline(p90, color='gray', linestyle='--', alpha=0.5, label=f'P90={p90:.4f}')
    axes[1, 0].set_xlabel('Absolute Error'); axes[1, 0].set_ylabel('Cumulative %')
    axes[1, 0].set_title(f'Cumulative Error Distribution', fontweight='bold')
    axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)
    
    # Error over time
    axes[1, 1].plot(abs_errors, alpha=0.5, linewidth=0.8, color='red')
    axes[1, 1].axhline(np.mean(abs_errors), color='blue', linestyle='--', label=f'Mean={np.mean(abs_errors):.4f}')
    axes[1, 1].set_xlabel('Time Index'); axes[1, 1].set_ylabel('Absolute Error')
    axes[1, 1].set_title(f'Error Over Time — {name}', fontweight='bold')
    axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(get_plot_path(f'residuals/04_error_analysis_{name.lower()}.png'), dpi=DPI, bbox_inches='tight')
    plt.close()


def plot_residual_analysis(y_actual, y_pred, name="Test"):
    """Residual analysis plots"""
    residuals = y_actual.flatten() - y_pred.flatten()
    y_p = y_pred.flatten()
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Residuals vs Predicted
    axes[0].scatter(y_p, residuals, alpha=0.4, s=10, c='steelblue')
    axes[0].axhline(0, color='red', linestyle='--', linewidth=2)
    axes[0].set_xlabel('Predicted Value'); axes[0].set_ylabel('Residual')
    axes[0].set_title(f'Residuals vs Predicted — {name}', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # QQ Plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1])
    axes[1].set_title(f'Q-Q Plot — {name}', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(get_plot_path(f'residuals/05_residual_analysis_{name.lower()}.png'), dpi=DPI, bbox_inches='tight')
    plt.close()


def plot_metrics_comparison(val_metrics, test_metrics):
    """Bar chart comparing val vs test metrics"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Key metrics comparison
    keys = ['MAE', 'RMSE', 'R2', 'EVS']
    val_vals = [val_metrics[k] for k in keys]
    test_vals = [test_metrics[k] for k in keys]
    
    x = np.arange(len(keys))
    w = 0.35
    bars1 = axes[0].bar(x - w/2, val_vals, w, label='Validation', color='#2196F3', alpha=0.8)
    bars2 = axes[0].bar(x + w/2, test_vals, w, label='Test', color='#FF5722', alpha=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(keys)
    axes[0].set_title('Metrics Comparison: Val vs Test', fontweight='bold')
    axes[0].legend(); axes[0].grid(True, alpha=0.3, axis='y')
    for b in [bars1, bars2]:
        for bar in b:
            axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                        f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=8)
    
    # Overfitting check
    keys2 = ['MAE', 'RMSE', 'R2']
    diffs = [(test_metrics[k] - val_metrics[k]) / max(abs(val_metrics[k]), 1e-10) * 100 for k in keys2]
    colors = ['green' if abs(d) < 10 else 'orange' if abs(d) < 20 else 'red' for d in diffs]
    axes[1].barh(keys2, diffs, color=colors, alpha=0.8)
    axes[1].axvline(0, color='black', linewidth=1)
    axes[1].set_xlabel('% Difference (Test - Val)')
    axes[1].set_title('Overfitting Check (|diff| < 10% = Good)', fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(get_plot_path('model_performance/06_metrics_comparison.png'), dpi=DPI, bbox_inches='tight')
    plt.close()


def plot_prediction_intervals(y_actual, y_pred, name="Test"):
    """Plot with confidence intervals"""
    y_a, y_p = y_actual.flatten(), y_pred.flatten()
    errors = y_a - y_p
    std_err = np.std(errors)
    
    fig, ax = plt.subplots(figsize=(16, 6))
    x = np.arange(min(200, len(y_a)))  # Show first 200 points for clarity
    
    ax.plot(x, y_a[:len(x)], 'b-', label='Actual', linewidth=2, alpha=0.8)
    ax.plot(x, y_p[:len(x)], 'r-', label='Predicted', linewidth=2, alpha=0.8)
    ax.fill_between(x, y_p[:len(x)] - 1.96*std_err, y_p[:len(x)] + 1.96*std_err,
                    alpha=0.2, color='red', label='95% CI')
    ax.set_title(f'Predictions with 95% Confidence Interval — {name}', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(get_plot_path(f'advanced/07_prediction_intervals_{name.lower()}.png'), dpi=DPI, bbox_inches='tight')
    plt.close()


def plot_hourly_performance(y_actual, y_pred, dates, name="Test"):
    """Performance breakdown by hour of day"""
    y_a, y_p = y_actual.flatten(), y_pred.flatten()
    try:
        hours = pd.DatetimeIndex(dates).hour
    except:
        return
    
    df = pd.DataFrame({'actual': y_a, 'predicted': y_p, 'hour': hours, 'error': np.abs(y_a - y_p)})
    hourly = df.groupby('hour').agg({'error': ['mean', 'std'], 'actual': 'mean'}).reset_index()
    hourly.columns = ['hour', 'mae', 'std', 'avg_power']
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    axes[0].bar(hourly['hour'], hourly['mae'], color='#FF5722', alpha=0.7)
    axes[0].errorbar(hourly['hour'], hourly['mae'], yerr=hourly['std'], fmt='none', color='black', capsize=3)
    axes[0].set_xlabel('Hour of Day'); axes[0].set_ylabel('MAE')
    axes[0].set_title(f'MAE by Hour — {name}', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].bar(hourly['hour'], hourly['avg_power'], color='#2196F3', alpha=0.7, label='Avg Actual')
    axes[1].set_xlabel('Hour of Day'); axes[1].set_ylabel('Average Power')
    axes[1].set_title(f'Average Power by Hour — {name}', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(get_plot_path(f'advanced/08_hourly_performance_{name.lower()}.png'), dpi=DPI, bbox_inches='tight')
    plt.close()


def plot_feature_importance_correlation(dataset):
    """Feature correlation heatmap"""
    feature_names = dataset.get('feature_names', [])
    if not feature_names or len(feature_names) > 50:
        return
    
    # Use a sample from training data
    X_sample = dataset['X_train'][:500, -1, :]  # Last timestep
    if X_sample.shape[1] != len(feature_names):
        return
    
    df = pd.DataFrame(X_sample, columns=feature_names)
    corr = df.corr()
    
    fig, ax = plt.subplots(figsize=(min(20, len(feature_names)), min(16, len(feature_names) * 0.8)))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=len(feature_names) <= 20, fmt='.2f',
                cmap='RdBu_r', center=0, ax=ax, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(get_plot_path('feature_analysis/09_correlation_matrix.png'), dpi=DPI, bbox_inches='tight')
    plt.close()


def plot_data_distribution(dataset):
    """Distribution of features"""
    feature_names = dataset.get('feature_names', [])
    X_sample = dataset['X_train'][:1000, -1, :]
    if X_sample.shape[1] != len(feature_names):
        return
    
    n_features = min(len(feature_names), 16)
    cols = 4
    rows = (n_features + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(20, rows * 4))
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    
    for i in range(n_features):
        axes[i].hist(X_sample[:, i], bins=30, alpha=0.7, color='steelblue', edgecolor='black')
        axes[i].set_title(feature_names[i][:20], fontsize=9, fontweight='bold')
        axes[i].grid(True, alpha=0.3)
    
    for i in range(n_features, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('Feature Distributions (Training Data)', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(get_plot_path('data_analysis/10_feature_distributions.png'), dpi=DPI, bbox_inches='tight')
    plt.close()


def plot_target_analysis(dataset, target_col='AC_POWER'):
    """Target variable analysis"""
    y_train = dataset['y_train'].flatten()
    y_val = dataset['y_val'].flatten()
    y_test = dataset['y_test'].flatten()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, (data, name, color) in enumerate([
        (y_train, 'Train', '#2196F3'), (y_val, 'Val', '#FF9800'), (y_test, 'Test', '#4CAF50')
    ]):
        axes[i].hist(data, bins=40, alpha=0.7, color=color, edgecolor='black')
        axes[i].axvline(np.mean(data), color='red', linestyle='--', label=f'Mean={np.mean(data):.3f}')
        axes[i].set_title(f'{name} Target Distribution', fontweight='bold')
        axes[i].legend(); axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(get_plot_path('data_analysis/11_target_distribution.png'), dpi=DPI, bbox_inches='tight')
    plt.close()


def create_results_csv(y_test, y_pred, dates_test):
    """Save prediction results to CSV"""
    results_df = pd.DataFrame({
        'DateTime': dates_test,
        'Actual': y_test.flatten(),
        'Predicted': y_pred.flatten(),
        'Error': y_test.flatten() - y_pred.flatten(),
        'AbsError': np.abs(y_test.flatten() - y_pred.flatten())
    })
    path = get_plot_path('../prediction_results.csv')
    results_df.to_csv(path, index=False)
    print(f"    ✓ Results CSV saved")
    return results_df


def generate_report(val_metrics, test_metrics, history, dataset):
    """Generate a text report"""
    report = []
    report.append("=" * 70)
    report.append("  SOLAR FORECASTING — MODEL EVALUATION REPORT")
    report.append("=" * 70)
    report.append(f"\nTraining Summary:")
    report.append(f"  Epochs trained: {len(history.history['loss'])}")
    report.append(f"  Best val loss:  {min(history.history['val_loss']):.6f}")
    report.append(f"  Final lr:       {history.history.get('lr', ['N/A'])[-1]}")
    report.append(f"\nDataset Summary:")
    report.append(f"  Train samples: {len(dataset['X_train'])}")
    report.append(f"  Val samples:   {len(dataset['X_val'])}")
    report.append(f"  Test samples:  {len(dataset['X_test'])}")
    report.append(f"  Features:      {dataset['X_train'].shape[2]}")
    report.append(f"\nValidation Metrics:")
    for k, v in val_metrics.items():
        report.append(f"  {k:15s}: {v:.6f}")
    report.append(f"\nTest Metrics:")
    for k, v in test_metrics.items():
        report.append(f"  {k:15s}: {v:.6f}")
    
    report_text = "\n".join(report)
    with open('reports/evaluation_report.txt', 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"    ✓ Report saved to reports/evaluation_report.txt")
    return report_text


def evaluate_pipeline(model, dataset, history, scaler=None):
    """Complete evaluation pipeline with 15+ visualizations"""
    print("\n" + "=" * 70)
    print("  STEP 7: EVALUATION & VISUALIZATION")
    print("=" * 70)
    
    # Evaluate
    y_val_pred, val_metrics = evaluate_model(model, dataset['X_val'], dataset['y_val'], "Validation")
    y_test_pred, test_metrics = evaluate_model(model, dataset['X_test'], dataset['y_test'], "Test")
    
    # Generate all plots
    print("\n  Generating visualizations...")
    
    plot_training_history(history)
    plot_lr_schedule(history)
    
    plot_actual_vs_predicted(dataset['y_val'], y_val_pred, "Validation")
    plot_actual_vs_predicted(dataset['y_test'], y_test_pred, "Test")
    
    plot_error_distribution(dataset['y_val'], y_val_pred, "Validation")
    plot_error_distribution(dataset['y_test'], y_test_pred, "Test")
    
    plot_residual_analysis(dataset['y_val'], y_val_pred, "Validation")
    plot_residual_analysis(dataset['y_test'], y_test_pred, "Test")
    
    plot_metrics_comparison(val_metrics, test_metrics)
    
    plot_prediction_intervals(dataset['y_test'], y_test_pred, "Test")
    
    plot_hourly_performance(dataset['y_test'], y_test_pred, dataset['dates_test'], "Test")
    
    plot_feature_importance_correlation(dataset)
    plot_data_distribution(dataset)
    plot_target_analysis(dataset)
    
    # Results CSV
    create_results_csv(dataset['y_test'], y_test_pred, dataset['dates_test'])
    
    # Text report
    generate_report(val_metrics, test_metrics, history, dataset)
    
    print(f"\n  ✓ All visualizations generated!")
    
    return {
        'val_metrics': val_metrics,
        'test_metrics': test_metrics,
        'y_val_pred': y_val_pred,
        'y_test_pred': y_test_pred,
    }
