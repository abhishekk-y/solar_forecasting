"""
Model architecture module
Defines the Hybrid CNN-LSTM model for solar power forecasting
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from utils import print_step


def create_cnn_lstm_model(input_shape):
    """
    Create Hybrid CNN-LSTM model
    
    Architecture:
    - Conv1D layers for spatial feature extraction
    - LSTM layers for temporal pattern recognition
    - Dense layers for final prediction
    
    Args:
        input_shape: Tuple of (timesteps, features)
        
    Returns:
        Compiled Keras model
    """
    print_step(1, "Building Hybrid CNN-LSTM Model")
    
    model = Sequential([
        # First Conv1D block
        layers.Conv1D(
            filters=64, 
            kernel_size=3, 
            activation='relu', 
            input_shape=input_shape
        ),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.2),
        
        # Second Conv1D block
        layers.Conv1D(
            filters=128, 
            kernel_size=3, 
            activation='relu'
        ),
        layers.MaxPooling1D(pool_size=2),
        
        # First LSTM layer
        layers.LSTM(100, return_sequences=True),
        layers.Dropout(0.2),
        
        # Second LSTM layer
        layers.LSTM(50),
        
        # Dense layers
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ])
    
    print(f"  ✓ Model architecture created")
    print_model_summary(model)
    
    return model


def compile_model(model, learning_rate=0.001):
    """
    Compile the model with optimizer, loss, and metrics
    
    Args:
        model: Keras model to compile
        learning_rate: Learning rate for Adam optimizer
        
    Returns:
        Compiled model
    """
    print_step(2, "Compiling Model")
    
    optimizer = Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='mse',
        metrics=['mae']
    )
    
    print(f"  Optimizer: Adam (learning_rate={learning_rate})")
    print(f"  Loss: Mean Squared Error (MSE)")
    print(f"  Metrics: Mean Absolute Error (MAE)")
    print(f"  ✓ Model compiled")
    
    return model


def get_early_stopping_callback(patience=5):
    """
    Create EarlyStopping callback
    
    Args:
        patience: Number of epochs with no improvement to wait before stopping
        
    Returns:
        EarlyStopping callback
    """
    return EarlyStopping(
        monitor='val_loss',
        patience=patience,
        restore_best_weights=True,
        verbose=1
    )


def print_model_summary(model):
    """
    Print model architecture summary
    
    Args:
        model: Keras model
    """
    print(f"\n  Model Summary:")
    print(f"  " + "-"*56)
    
    total_params = model.count_params()
    trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
    non_trainable_params = total_params - trainable_params
    
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    print(f"  Non-trainable: {non_trainable_params:,}")
    print(f"  " + "-"*56)


def build_and_compile_model(input_shape, learning_rate=0.001):
    """
    Build and compile the complete model
    
    Args:
        input_shape: Tuple of (timesteps, features)
        learning_rate: Learning rate for Adam optimizer
        
    Returns:
        Compiled Keras model
    """
    print("\n" + "="*60)
    print("  STEP 5: HYBRID CNN-LSTM MODEL")
    print("="*60)
    
    model = create_cnn_lstm_model(input_shape)
    model = compile_model(model, learning_rate)
    
    return model
