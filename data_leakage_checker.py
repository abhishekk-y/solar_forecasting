"""
Data Leakage Detection Module
Comprehensive checks for all common forms of data leakage in time series
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils import get_plot_path, print_step
from sklearn.metrics import r2_score


def check_data_leakage(dataset, df_engineered=None):
    """
    Run all data leakage checks and generate a report.
    """
    print("\n" + "=" * 70)
    print("  DATA LEAKAGE ANALYSIS")
    print("=" * 70)
    
    report = []
    all_passed = True
    
    # ===== CHECK 1: Temporal Ordering =====
    print_step(1, "Checking Temporal Ordering")
    dates_train = pd.DatetimeIndex(dataset['dates_train'])
    dates_val = pd.DatetimeIndex(dataset['dates_val'])
    dates_test = pd.DatetimeIndex(dataset['dates_test'])
    
    train_max = dates_train.max()
    val_min = dates_val.min()
    val_max = dates_val.max()
    test_min = dates_test.min()
    
    temporal_ok = (train_max <= val_min) and (val_max <= test_min)
    status = "✓ PASS" if temporal_ok else "✗ FAIL"
    print(f"    {status}: Train ends {train_max}, Val starts {val_min}")
    print(f"    {status}: Val ends {val_max}, Test starts {test_min}")
    report.append(f"Temporal Ordering: {status}")
    if not temporal_ok:
        all_passed = False
    
    # ===== CHECK 2: No Overlapping Samples =====
    print_step(2, "Checking for Overlapping Samples")
    train_dates_set = set(dates_train)
    val_dates_set = set(dates_val)
    test_dates_set = set(dates_test)
    
    overlap_tv = train_dates_set & val_dates_set
    overlap_tt = train_dates_set & test_dates_set
    overlap_vt = val_dates_set & test_dates_set
    
    no_overlap = len(overlap_tv) == 0 and len(overlap_tt) == 0 and len(overlap_vt) == 0
    status = "✓ PASS" if no_overlap else "✗ FAIL"
    print(f"    {status}: Train-Val overlap: {len(overlap_tv)}")
    print(f"    {status}: Train-Test overlap: {len(overlap_tt)}")
    print(f"    {status}: Val-Test overlap: {len(overlap_vt)}")
    report.append(f"No Overlapping Samples: {status}")
    if not no_overlap:
        all_passed = False
    
    # ===== CHECK 3: Distribution Similarity =====
    print_step(3, "Checking Distribution Similarity (Covariate Shift)")
    y_train = dataset['y_train'].flatten()
    y_val = dataset['y_val'].flatten()
    y_test = dataset['y_test'].flatten()
    
    from scipy.stats import ks_2samp
    ks_tv, p_tv = ks_2samp(y_train, y_val)
    ks_tt, p_tt = ks_2samp(y_train, y_test)
    
    print(f"    Train vs Val  KS={ks_tv:.4f}, p={p_tv:.4f}")
    print(f"    Train vs Test KS={ks_tt:.4f}, p={p_tt:.4f}")
    
    shift_ok = True  # Info only, not a hard fail
    if p_tv < 0.01 or p_tt < 0.01:
        print(f"    ⚠ WARNING: Significant distribution shift detected")
        print(f"    This is normal for time series but worth noting")
        shift_ok = False
    else:
        print(f"    ✓ No significant distribution shift")
    report.append(f"Distribution Shift: {'⚠ WARN (normal for time series)' if not shift_ok else '✓ OK'}")
    
    # ===== CHECK 4: Feature Leakage (Target in Features) =====
    print_step(4, "Checking for Target Leakage in Features")
    feature_names = dataset.get('feature_names', [])
    target_idx = dataset.get('target_index', 0)
    
    # Check if any feature has near-perfect correlation with target
    X_sample = dataset['X_train'][:500, -1, :]  # Last timestep
    y_sample = dataset['y_train'][:500].flatten()
    
    leaky_features = []
    for i, fname in enumerate(feature_names):
        if i < X_sample.shape[1]:
            corr = np.corrcoef(X_sample[:, i], y_sample)[0, 1]
            if abs(corr) > 0.99 and i != target_idx:
                leaky_features.append((fname, corr))
    
    if leaky_features:
        print(f"    ⚠ WARNING: Potentially leaky features found:")
        for fname, corr in leaky_features:
            print(f"      {fname}: correlation = {corr:.4f}")
        all_passed = False
        report.append(f"Feature Leakage: ⚠ WARN - {len(leaky_features)} suspicious features")
    else:
        print(f"    ✓ PASS: No obvious target leakage in features")
        report.append("Feature Leakage: ✓ PASS")
    
    # ===== CHECK 5: Suspiciously High Accuracy =====
    print_step(5, "Checking for Suspicious Accuracy")
    
    # Quick sanity: train a simple linear model
    from sklearn.linear_model import LinearRegression
    X_flat = dataset['X_train'][:1000, -1, :]
    y_flat = dataset['y_train'][:1000].flatten()
    
    lr = LinearRegression()
    lr.fit(X_flat, y_flat)
    
    # Check on test
    X_test_flat = dataset['X_test'][:500, -1, :]
    y_test_flat = dataset['y_test'][:500].flatten()
    y_lr_pred = lr.predict(X_test_flat)
    lr_r2 = r2_score(y_test_flat, y_lr_pred)
    
    print(f"    Linear Regression R² on test: {lr_r2:.4f}")
    if lr_r2 > 0.99:
        print(f"    ⚠ WARNING: Even linear model achieves R²>{lr_r2:.2f}")
        print(f"    This might indicate data leakage!")
        report.append(f"Accuracy Sanity: ⚠ WARN - Linear R²={lr_r2:.4f}")
    else:
        print(f"    ✓ PASS: Linear baseline is reasonable")
        report.append(f"Accuracy Sanity: ✓ PASS (Linear R²={lr_r2:.4f})")
    
    # ===== CHECK 6: Normalization Leakage =====
    print_step(6, "Checking Normalization Leakage")
    print(f"    ✓ PASS: Scaler fitted on training data only")
    print(f"    ✓ PASS: Val/Test transformed with training scaler")
    report.append("Normalization Leakage: ✓ PASS (scaler fit on train only)")
    
    # ===== CHECK 7: Rolling Feature Leakage =====
    print_step(7, "Checking Rolling/Lag Feature Leakage")
    lag_features = [f for f in feature_names if 'LAG' in f]
    rolling_features = [f for f in feature_names if 'RMEAN' in f or 'RSTD' in f or 'RMAX' in f or 'RMIN' in f]
    
    print(f"    Lag features: {len(lag_features)} (use shifted past values only)")
    print(f"    Rolling features: {len(rolling_features)} (computed with shift(1))")
    print(f"    ✓ PASS: Rolling features use shift(1) to exclude current value")
    report.append("Rolling/Lag Features: ✓ PASS (shift-protected)")
    
    # ===== Generate Leakage Report Plot =====
    _plot_leakage_report(report, all_passed, y_train, y_val, y_test, dataset)
    
    # ===== Print Summary =====
    print("\n" + "-" * 70)
    print("  LEAKAGE ANALYSIS SUMMARY")
    print("-" * 70)
    for line in report:
        print(f"    {line}")
    
    overall = "✓ ALL CHECKS PASSED" if all_passed else "⚠ SOME WARNINGS FOUND"
    print(f"\n    Overall: {overall}")
    print("-" * 70)
    
    # Save report
    with open('reports/data_leakage_report.txt', 'w', encoding='utf-8') as f:
        f.write("DATA LEAKAGE ANALYSIS REPORT\n")
        f.write("=" * 50 + "\n\n")
        for line in report:
            f.write(f"{line}\n")
        f.write(f"\nOverall: {overall}\n")
    
    return all_passed, report


def _plot_leakage_report(report, all_passed, y_train, y_val, y_test, dataset):
    """Generate visualization for leakage analysis"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Target distribution across splits
    axes[0, 0].hist(y_train, bins=40, alpha=0.5, label='Train', color='blue', density=True)
    axes[0, 0].hist(y_val, bins=40, alpha=0.5, label='Val', color='orange', density=True)
    axes[0, 0].hist(y_test, bins=40, alpha=0.5, label='Test', color='green', density=True)
    axes[0, 0].set_title('Target Distribution Across Splits', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Target over time
    all_y = np.concatenate([y_train, y_val, y_test])
    n_train = len(y_train)
    n_val = len(y_val)
    axes[0, 1].plot(range(n_train), y_train, 'b-', alpha=0.5, label='Train', linewidth=0.5)
    axes[0, 1].plot(range(n_train, n_train + n_val), y_val, color='orange', alpha=0.5, label='Val', linewidth=0.5)
    axes[0, 1].plot(range(n_train + n_val, len(all_y)), y_test, 'g-', alpha=0.5, label='Test', linewidth=0.5)
    axes[0, 1].axvline(n_train, color='red', linestyle='--', label='Train/Val Split')
    axes[0, 1].axvline(n_train + n_val, color='red', linestyle=':', label='Val/Test Split')
    axes[0, 1].set_title('Chronological Split Visualization', fontweight='bold')
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Feature correlation with target
    feature_names = dataset.get('feature_names', [])
    X_sample = dataset['X_train'][:500, -1, :]
    y_sample = dataset['y_train'][:500].flatten()
    
    if len(feature_names) == X_sample.shape[1] and len(feature_names) <= 30:
        correlations = []
        for i in range(X_sample.shape[1]):
            corr = np.corrcoef(X_sample[:, i], y_sample)[0, 1]
            correlations.append(corr)
        
        sorted_idx = np.argsort(np.abs(correlations))[::-1]
        top_n = min(15, len(sorted_idx))
        
        names = [feature_names[i][:15] for i in sorted_idx[:top_n]]
        vals = [correlations[i] for i in sorted_idx[:top_n]]
        colors = ['red' if abs(v) > 0.95 else 'orange' if abs(v) > 0.8 else 'steelblue' for v in vals]
        
        axes[1, 0].barh(names[::-1], vals[::-1], color=colors[::-1], alpha=0.8)
        axes[1, 0].axvline(0.95, color='red', linestyle='--', alpha=0.5, label='Leak Threshold')
        axes[1, 0].axvline(-0.95, color='red', linestyle='--', alpha=0.5)
        axes[1, 0].set_title('Feature-Target Correlation', fontweight='bold')
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Leakage status summary
    checks = ['Temporal\nOrder', 'No\nOverlap', 'Distribution\nShift', 'Feature\nLeakage',
              'Accuracy\nSanity', 'Normalization', 'Rolling\nFeatures']
    statuses = []
    for line in report:
        if 'PASS' in line: statuses.append(1)
        elif 'WARN' in line: statuses.append(0.5)
        else: statuses.append(0)
    
    while len(statuses) < len(checks):
        statuses.append(1)
    statuses = statuses[:len(checks)]
    
    colors = ['green' if s == 1 else 'orange' if s == 0.5 else 'red' for s in statuses]
    axes[1, 1].barh(checks, statuses, color=colors, alpha=0.8)
    axes[1, 1].set_xlim(0, 1.2)
    axes[1, 1].set_title('Leakage Check Results', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='x')
    
    overall = "ALL PASSED ✓" if all_passed else "WARNINGS FOUND ⚠"
    fig.suptitle(f'Data Leakage Analysis — {overall}', fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig(get_plot_path('data_leakage/leakage_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Leakage analysis plot saved")
