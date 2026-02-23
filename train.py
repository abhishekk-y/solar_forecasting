"""
Model training module
Handles training loop with callbacks and monitoring
"""

import numpy as np
from tensorflow.keras.callbacks import EarlyStopping
from utils import print_step, print_section


def train_model(model, X_train, y_train, X_val, y_val, 
                epochs=30, batch_size=32, patience=5):
    """
    Train the model with validation
    
    Args:
        model: Compiled Keras model
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        epochs: Maximum number of epochs
        batch_size: Batch size
        patience: EarlyStopping patience
        
    Returns:
        Training history object
    """
    print_step(1, f"Training Model ({epochs} epochs, batch_size={batch_size})")
    
    # Early stopping callback
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=patience,
        restore_best_weights=True,
        verbose=1
    )
    
    # Train model
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=[early_stopping],
        verbose=1
    )
    
    print(f"\n  ✓ Training complete")
    print(f"  Total epochs trained: {len(history.history['loss'])}")
    print(f"  Final training loss: {history.history['loss'][-1]:.6f}")
    print(f"  Final validation loss: {history.history['val_loss'][-1]:.6f}")
    
    return history


def train_pipeline(model, dataset, epochs=30, batch_size=32, patience=5):
    """
    Complete training pipeline
    
    Args:
        model: Compiled Keras model
        dataset: Dictionary with training/validation data
        epochs: Maximum number of epochs
        batch_size: Batch size
        patience: EarlyStopping patience
        
    Returns:
        Training history object
    """
    print("\n" + "="*60)
    print("  STEP 6: MODEL TRAINING")
    print("="*60)
    
    history = train_model(
        model,
        dataset['X_train'],
        dataset['y_train'],
        dataset['X_val'],
        dataset['y_val'],
        epochs=epochs,
        batch_size=batch_size,
        patience=patience
    )
    
    return history
