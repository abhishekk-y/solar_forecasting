"""
Enhanced Model Architecture Module
Multiple model architectures for comparison:
1. Enhanced CNN-LSTM (primary)
2. Bidirectional LSTM
3. Attention-based CNN-LSTM
4. XGBoost baseline
"""

import numpy as np
from utils import print_step

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


def create_enhanced_cnn_lstm(input_shape, dropout_rate=0.3):
    """
    Enhanced Hybrid CNN-LSTM with deeper architecture,
    batch normalization, and residual-like connections.
    """
    print_step(1, "Building Enhanced CNN-LSTM Model")
    
    inputs = layers.Input(shape=input_shape, name='input')
    
    # === CNN Feature Extraction ===
    # Block 1
    x = layers.Conv1D(64, kernel_size=3, padding='same', activation='relu', name='conv1')(inputs)
    x = layers.BatchNormalization(name='bn1')(x)
    x = layers.Conv1D(64, kernel_size=3, padding='same', activation='relu', name='conv1b')(x)
    x = layers.BatchNormalization(name='bn1b')(x)
    x = layers.MaxPooling1D(pool_size=2, name='pool1')(x)
    x = layers.Dropout(dropout_rate, name='drop1')(x)
    
    # Block 2
    x = layers.Conv1D(128, kernel_size=3, padding='same', activation='relu', name='conv2')(x)
    x = layers.BatchNormalization(name='bn2')(x)
    x = layers.Conv1D(128, kernel_size=3, padding='same', activation='relu', name='conv2b')(x)
    x = layers.BatchNormalization(name='bn2b')(x)
    x = layers.MaxPooling1D(pool_size=2, name='pool2')(x)
    x = layers.Dropout(dropout_rate, name='drop2')(x)
    
    # Block 3
    x = layers.Conv1D(256, kernel_size=3, padding='same', activation='relu', name='conv3')(x)
    x = layers.BatchNormalization(name='bn3')(x)
    x = layers.Dropout(dropout_rate * 0.5, name='drop3')(x)
    
    # === LSTM Temporal Modeling ===
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, name='lstm1'), name='bilstm1')(x)
    x = layers.Dropout(dropout_rate, name='drop4')(x)
    
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=False, name='lstm2'), name='bilstm2')(x)
    x = layers.Dropout(dropout_rate, name='drop5')(x)
    
    # === Dense Head ===
    x = layers.Dense(128, activation='relu', name='dense1')(x)
    x = layers.BatchNormalization(name='bn_dense1')(x)
    x = layers.Dropout(dropout_rate * 0.5, name='drop6')(x)
    
    x = layers.Dense(64, activation='relu', name='dense2')(x)
    x = layers.Dense(32, activation='relu', name='dense3')(x)
    
    outputs = layers.Dense(1, name='output')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name='Enhanced_CNN_BiLSTM')
    
    print(f"    ✓ Model created: {model.name}")
    print(f"    Parameters: {model.count_params():,}")
    
    return model


def create_attention_model(input_shape, dropout_rate=0.3):
    """
    CNN-LSTM with Self-Attention mechanism.
    """
    print_step(1, "Building Attention CNN-LSTM Model")
    
    inputs = layers.Input(shape=input_shape, name='input')
    
    # CNN blocks
    x = layers.Conv1D(64, 3, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Conv1D(128, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # LSTM
    x = layers.LSTM(128, return_sequences=True)(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # Self-Attention
    attention = layers.MultiHeadAttention(num_heads=4, key_dim=32)(x, x)
    x = layers.Add()([x, attention])
    x = layers.LayerNormalization()(x)
    
    # Global pooling
    x = layers.GlobalAveragePooling1D()(x)
    
    # Dense
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(1)(x)
    
    model = Model(inputs=inputs, outputs=outputs, name='Attention_CNN_LSTM')
    
    print(f"    ✓ Model created: {model.name}")
    print(f"    Parameters: {model.count_params():,}")
    
    return model


def create_simple_lstm(input_shape, dropout_rate=0.3):
    """Simple stacked LSTM for baseline comparison."""
    print_step(1, "Building Simple LSTM Baseline")
    
    model = Sequential([
        layers.LSTM(128, return_sequences=True, input_shape=input_shape),
        layers.Dropout(dropout_rate),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(dropout_rate),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ], name='Simple_LSTM')
    
    print(f"    ✓ Model created: {model.name}")
    print(f"    Parameters: {model.count_params():,}")
    
    return model


def compile_model(model, learning_rate=0.001):
    """Compile model with Huber loss (more robust than MSE)"""
    print_step(2, "Compiling Model")
    
    optimizer = Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='huber',  # More robust than MSE for outliers
        metrics=['mae', 'mse']
    )
    
    print(f"    Optimizer: Adam (lr={learning_rate})")
    print(f"    Loss: Huber (robust to outliers)")
    print(f"    Metrics: MAE, MSE")
    print(f"    ✓ Model compiled")
    
    return model


def get_callbacks(patience=10, min_lr=1e-6):
    """Get training callbacks"""
    
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1,
            min_delta=1e-5
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=patience // 2,
            min_lr=min_lr,
            verbose=1
        ),
    ]
    
    return callbacks


def build_and_compile_model(input_shape, model_type='enhanced', learning_rate=0.0005):
    """
    Build and compile a model of specified type.
    """
    print("\n" + "=" * 70)
    print(f"  STEP 5: MODEL ARCHITECTURE ({model_type.upper()})")
    print("=" * 70)
    
    if model_type == 'enhanced':
        model = create_enhanced_cnn_lstm(input_shape)
    elif model_type == 'attention':
        model = create_attention_model(input_shape)
    elif model_type == 'simple_lstm':
        model = create_simple_lstm(input_shape)
    else:
        model = create_enhanced_cnn_lstm(input_shape)
    
    model = compile_model(model, learning_rate)
    
    return model


def build_xgboost_model():
    """Build XGBoost model for comparison"""
    from xgboost import XGBRegressor
    
    model = XGBRegressor(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=20
    )
    
    return model
