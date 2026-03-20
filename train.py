"""
Enhanced Training Module
Advanced training with proper callbacks, learning rate scheduling,
and multi-model support
"""

import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from utils import print_step, print_section
from model import get_callbacks


def train_model(model, X_train, y_train, X_val, y_val,
                epochs=100, batch_size=32, patience=15):
    """
    Train the deep learning model with advanced callbacks.
    """
    print_step(1, f"Training Model ({epochs} max epochs, batch={batch_size}, patience={patience})")
    
    callbacks = get_callbacks(patience=patience)
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1,
        shuffle=False  # Important for time series!
    )
    
    final_epoch = len(history.history['loss'])
    print(f"\n    ✓ Training complete")
    print(f"    Epochs trained: {final_epoch}/{epochs}")
    print(f"    Final train loss: {history.history['loss'][-1]:.6f}")
    print(f"    Final val loss:   {history.history['val_loss'][-1]:.6f}")
    print(f"    Best val loss:    {min(history.history['val_loss']):.6f}")
    
    return history


def train_xgboost(model, X_train, y_train, X_val, y_val):
    """Train XGBoost model for comparison"""
    print_step(2, "Training XGBoost Model")
    
    # Reshape for XGBoost (flatten time dimension)
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    
    model.fit(
        X_train_flat, y_train.ravel(),
        eval_set=[(X_val_flat, y_val.ravel())],
        verbose=False
    )
    
    print(f"    ✓ XGBoost training complete")
    print(f"    Best iteration: {model.best_iteration}")
    print(f"    Best score: {model.best_score:.6f}")
    
    return model


def train_pipeline(model, dataset, epochs=100, batch_size=32, patience=15):
    """Complete training pipeline"""
    print("\n" + "=" * 70)
    print("  STEP 6: MODEL TRAINING")
    print("=" * 70)
    
    history = train_model(
        model,
        dataset['X_train'], dataset['y_train'],
        dataset['X_val'], dataset['y_val'],
        epochs=epochs,
        batch_size=batch_size,
        patience=patience
    )
    
    return history
