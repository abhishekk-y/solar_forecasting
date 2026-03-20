"""
Solar Power Forecasting — Ultimate V5 (Maximum Accuracy)
Per-plant models, stacking ensemble, deeper XGBoost tuning
"""

import os, sys, warnings, pickle
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd

from utils import create_directories, print_section, print_step, calculate_metrics, print_metrics
from preprocess import preprocess_pipeline
from feature_engineering import feature_engineering_pipeline
from dataset import create_dataset
from model import build_and_compile_model
from train import train_pipeline
from evaluate import evaluate_pipeline
from data_leakage_checker import check_data_leakage


def load_single_plant(gen_path, weather_path, plant_name="Plant"):
    """Load and merge a single plant's data"""
    gen = pd.read_csv(gen_path)
    gen['DATE_TIME'] = pd.to_datetime(gen['DATE_TIME'], dayfirst=True)
    
    gen_agg = gen.groupby('DATE_TIME').agg({
        'DC_POWER': 'sum', 'AC_POWER': 'sum',
        'DAILY_YIELD': 'mean', 'TOTAL_YIELD': 'mean'
    }).reset_index()
    
    weather = pd.read_csv(weather_path)
    weather['DATE_TIME'] = pd.to_datetime(weather['DATE_TIME'])
    weather = weather[['DATE_TIME', 'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'IRRADIATION']]
    
    merged = pd.merge(gen_agg, weather, on='DATE_TIME', how='inner')
    merged = merged.set_index('DATE_TIME').sort_index()
    
    print(f"  {plant_name}: {merged.shape} rows, {merged.index.min()} to {merged.index.max()}")
    return merged


def train_xgb_tuned(dataset, n_configs=48):
    """Extensive XGBoost tuning"""
    from xgboost import XGBRegressor
    from sklearn.metrics import r2_score
    
    X_tr = dataset['X_train'].reshape(dataset['X_train'].shape[0], -1)
    X_vl = dataset['X_val'].reshape(dataset['X_val'].shape[0], -1)
    y_tr, y_vl = dataset['y_train'].ravel(), dataset['y_val'].ravel()
    
    best_score, best_model = -999, None
    
    configs = [
        (n, d, lr)
        for n in [500, 1000, 1500, 2000]
        for d in [6, 8, 10, 14]
        for lr in [0.005, 0.01, 0.03]
    ]
    
    for i, (n, d, lr) in enumerate(configs):
        m = XGBRegressor(
            n_estimators=n, max_depth=d, learning_rate=lr,
            subsample=0.85, colsample_bytree=0.85,
            reg_alpha=0.01, reg_lambda=0.5,
            min_child_weight=2, gamma=0,
            random_state=42, n_jobs=-1,
            early_stopping_rounds=50
        )
        m.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)], verbose=False)
        score = r2_score(y_vl, m.predict(X_vl))
        
        if score > best_score:
            best_score, best_model = score, m
        
        if (i+1) % 12 == 0:
            print(f"    [{i+1}/{len(configs)}] Best Val R²={best_score:.6f}")
    
    print(f"    ✓ Final Best Val R²: {best_score:.6f}")
    return best_model


def train_stacking(dataset, dl_model, xgb_model):
    """Stacking: use DL + XGBoost predictions as features for a meta-learner"""
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    
    print_step(1, "Training Stacking Meta-Learner")
    
    # Generate base predictions on validation
    dl_val = dl_model.predict(dataset['X_val'], verbose=0).flatten()
    X_val_flat = dataset['X_val'].reshape(dataset['X_val'].shape[0], -1)
    xgb_val = xgb_model.predict(X_val_flat).flatten()
    
    # Stack: [dl_pred, xgb_pred] as features
    meta_X_val = np.column_stack([dl_val, xgb_val])
    y_val = dataset['y_val'].flatten()
    
    # Use part of val for training meta-learner, rest for validation
    n = len(meta_X_val)
    split = int(n * 0.6)
    
    meta_train_X, meta_val_X = meta_X_val[:split], meta_X_val[split:]
    meta_train_y, meta_val_y = y_val[:split], y_val[split:]
    
    # Try different Ridge alphas
    best_alpha, best_r2 = 1.0, -999
    for alpha in [0.001, 0.01, 0.1, 1.0, 10.0]:
        meta = Ridge(alpha=alpha)
        meta.fit(meta_train_X, meta_train_y)
        score = r2_score(meta_val_y, meta.predict(meta_val_X))
        if score > best_r2:
            best_r2, best_alpha = score, alpha
    
    # Retrain on full validation
    meta_model = Ridge(alpha=best_alpha)
    meta_model.fit(meta_X_val, y_val)
    
    print(f"    Stacking weights: DL={meta_model.coef_[0]:.4f}, XGB={meta_model.coef_[1]:.4f}")
    print(f"    ✓ Meta-learner trained")
    
    return meta_model


def plot_comparison(all_results):
    """Multi-model comparison plot"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from utils import get_plot_path
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    models = list(all_results.keys())
    colors = ['#1976D2', '#D32F2F', '#388E3C', '#7B1FA2', '#FF6F00'][:len(models)]
    
    for ax, metric, title in [
        (axes[0,0], 'R2', 'R2 Score (Higher = Better)'),
        (axes[0,1], 'MAE', 'MAE (Lower = Better)'),
        (axes[1,0], 'RMSE', 'RMSE (Lower = Better)')
    ]:
        vals = [all_results[m][metric] for m in models]
        bars = ax.bar(range(len(models)), vals, color=colors, alpha=0.85)
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+max(vals)*0.02,
                   f'{v:.4f}', ha='center', fontweight='bold', fontsize=10)
        ax.set_xticks(range(len(models))); ax.set_xticklabels(models, fontsize=9)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
    
    axes[1,1].axis('off')
    headers = ['Model', 'R2', 'MAE', 'RMSE', 'EVS']
    rows = [[m, f"{all_results[m]['R2']:.4f}", f"{all_results[m]['MAE']:.4f}",
             f"{all_results[m]['RMSE']:.4f}", f"{all_results[m]['EVS']:.4f}"] for m in models]
    t = axes[1,1].table(cellText=rows, colLabels=headers, cellLoc='center', loc='center')
    t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 2)
    axes[1,1].set_title('Final Metrics', fontsize=14, fontweight='bold', pad=20)
    
    plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(get_plot_path('model_performance/model_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()


def main():
    print_section("SOLAR POWER FORECASTING — ULTIMATE V5")
    print("  Per-Plant Training | Stacking Ensemble | 67 Features")
    create_directories()

    # ===== LOAD PLANT 1 (larger, more consistent data) =====
    print_section("LOADING PLANT 1 DATA")
    df = load_single_plant(
        'data/Plant_1_Generation_Data.csv',
        'data/Plant_1_Weather_Sensor_Data.csv', "Plant 1"
    )

    # PREPROCESS
    df_clean = preprocess_pipeline(df, remove_night=False)

    # FEATURE ENGINEERING
    df_eng = feature_engineering_pipeline(df_clean, target_col='AC_POWER')
    print(f"\n  Features: {len(df_eng.columns)}, Samples: {len(df_eng)}")

    # DATASET (lookback=8 → 2 hours at 15-min intervals, more training samples)
    dataset = create_dataset(df_eng, target_col='AC_POWER', lookback_hours=8,
                            train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)

    # LEAKAGE CHECK
    leakage_ok, _ = check_data_leakage(dataset)

    # CNN-BiLSTM
    print_section("CNN-BiLSTM TRAINING")
    input_shape = (dataset['X_train'].shape[1], dataset['X_train'].shape[2])
    dl_model = build_and_compile_model(input_shape, model_type='enhanced', learning_rate=0.001)
    history = train_pipeline(dl_model, dataset, epochs=200, batch_size=64, patience=25)
    results = evaluate_pipeline(dl_model, dataset, history)

    # XGBOOST
    print_section("XGBOOST TUNING (48 configs)")
    xgb_model = train_xgb_tuned(dataset, n_configs=48)
    
    X_test_flat = dataset['X_test'].reshape(dataset['X_test'].shape[0], -1)
    xgb_pred = xgb_model.predict(X_test_flat).reshape(-1, 1)
    xgb_metrics = calculate_metrics(dataset['y_test'], xgb_pred)
    print_metrics(xgb_metrics, "XGBoost Test")

    # STACKING ENSEMBLE
    print_section("STACKING ENSEMBLE")
    meta_model = train_stacking(dataset, dl_model, xgb_model)
    
    dl_test = dl_model.predict(dataset['X_test'], verbose=0).flatten()
    xgb_test = xgb_model.predict(X_test_flat).flatten()
    meta_X_test = np.column_stack([dl_test, xgb_test])
    stack_pred = meta_model.predict(meta_X_test).reshape(-1, 1)
    stack_metrics = calculate_metrics(dataset['y_test'], stack_pred)
    print_metrics(stack_metrics, "Stacking Ensemble Test")

    # SIMPLE WEIGHTED ENSEMBLE
    from sklearn.metrics import r2_score
    best_w, best_r2 = 0, -999
    dl_val = dl_model.predict(dataset['X_val'], verbose=0).flatten()
    X_val_flat = dataset['X_val'].reshape(dataset['X_val'].shape[0], -1)
    xgb_val = xgb_model.predict(X_val_flat).flatten()
    for w in np.arange(0, 1.05, 0.05):
        r2 = r2_score(dataset['y_val'].flatten(), w*dl_val+(1-w)*xgb_val)
        if r2 > best_r2: best_r2, best_w = r2, w
    
    ens_pred = (best_w*dl_test + (1-best_w)*xgb_test).reshape(-1, 1)
    ens_metrics = calculate_metrics(dataset['y_test'], ens_pred)

    # COMPARISON
    all_results = {
        'CNN-BiLSTM': results['test_metrics'],
        'XGBoost': xgb_metrics,
        'Weighted\nEnsemble': ens_metrics,
        'Stacking\nEnsemble': stack_metrics,
    }
    plot_comparison(all_results)

    # SAVE
    print_section("SAVING")
    dl_model.save('models/solar_forecasting_model.h5')
    pickle.dump(xgb_model, open('models/xgboost_model.pkl', 'wb'))
    pickle.dump(meta_model, open('models/stacking_model.pkl', 'wb'))

    # SUMMARY
    print_section("FINAL RESULTS")
    best_name = max(all_results, key=lambda k: all_results[k]['R2'])
    print(f"\n  {'Model':<20} {'R2':>8} {'MAE':>8} {'RMSE':>8} {'EVS':>8}")
    print(f"  {'='*54}")
    for name, m in all_results.items():
        n = name.replace('\n', ' ')
        tag = " << BEST" if name == best_name else ""
        print(f"  {n:<20} {m['R2']:>8.4f} {m['MAE']:>8.4f} {m['RMSE']:>8.4f} {m['EVS']:>8.4f}{tag}")
    
    print(f"\n  Leakage: {'ALL CLEAR' if leakage_ok else 'WARN'}")
    pc = sum(1 for r,d,f in os.walk('plots') for ff in f if ff.endswith('.png'))
    print(f"  Plots: {pc} | Features: {dataset['X_train'].shape[2]} | Samples: {len(dataset['X_train'])}")
    print("=" * 70)

    return dl_model, xgb_model, dataset, history, all_results

if __name__ == "__main__":
    dl_model, xgb_model, dataset, history, all_results = main()
