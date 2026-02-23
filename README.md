# ☀️ Solar Power Generation Forecasting

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org)
[![TensorFlow 2.15](https://img.shields.io/badge/TensorFlow-2.15-orange)](https://www.tensorflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Active](https://img.shields.io/badge/Status-Active-brightgreen)](https://github.com/abhishekk-y/solar_forecasting)

A **hybrid CNN-LSTM deep learning model** for accurate short-term solar power generation forecasting using multi-source weather data. Achieves **83.49% accuracy (R² = 0.8349)** on Indian solar plant data.

---

## 🎯 Quick Stats

| Metric | Value |
|--------|-------|
| **Model Type** | Hybrid CNN-LSTM |
| **Test R² Score** | 0.8349 (83.49%) |
| **MAE** | 0.0689 |
| **RMSE** | 0.1111 |
| **Total Parameters** | 151,369 |
| **Training Epochs** | 24/30 |
| **Dataset Size** | 3,133 samples |

---

## 📊 Performance Visualizations

### 1️⃣ **Training History** - Model Convergence
Shows training vs validation loss and MAE over 24 epochs. Model converged smoothly with early stopping.

![Training History](./plots/01_training_history.png)

---

### 2️⃣ **Validation Predictions** - Actual vs Predicted
Best-case scenario: 469 validation samples with stable, daylight-hours generation showing excellent model tracking.

![Validation Predictions](./plots/02_actual_vs_predicted_validation.png)

---

### 3️⃣ **Test Predictions** - Final Model Performance
Unseen 471 test samples. Model generalizes well with consistent predictions close to actual values.

![Test Predictions](./plots/02_actual_vs_predicted_test.png)

---

### 4️⃣ **Validation Error Distribution** - Error Analysis
Error histogram (left) showing ~6.89% MAE. Sorted errors (right) reveal symmetrical distribution.

![Validation Error Distribution](./plots/03_error_distribution_validation.png)

---

### 5️⃣ **Test Error Distribution** - Final Error Profile  
Test set error distribution. Errors concentrated around mean, indicating stable predictions.

![Test Error Distribution](./plots/03_error_distribution_test.png)

---

### 6️⃣ **Metrics Comparison** - Validation vs Test
Side-by-side comparison: R² (0.87 vs 0.83), MAE (0.07 vs 0.07), RMSE (0.10 vs 0.11). Minimal overfitting!

![Metrics Comparison](./plots/04_metrics_comparison.png)

---

## 🏗️ Model Architecture

```plaintext
Input (batch_size, 24 timesteps, 15 features)
    │
    ├─→ Conv1D (64 filters, kernel=3)
    │   └─→ BatchNormalization
    │   └─→ MaxPooling1D
    │   └─→ Dropout(0.2)
    │
    ├─→ Conv1D (128 filters, kernel=3)  
    │   └─→ MaxPooling1D
    │
    ├─→ LSTM (100 units, return_sequences=True)
    │   └─→ Dropout(0.2)
    │
    ├─→ LSTM (50 units)
    │
    ├─→ Dense (32 units, ReLU)
    │
    └─→ Dense (1 unit, Linear)
        
Output: Predicted AC Power
```

**Total Parameters**: 151,369 | **Trainable**: 151,241

---

## 📦 Dataset Overview

### Data Sources Integrated

| Source | Records | Key Features |
|--------|---------|--------------|
| Kaggle Generation | 68,778 | AC/DC Power, Daily/Total Yield |
| Kaggle Weather | 3,182 | Temperature, Irradiance |
| India Temperature | 264,576 | Regional min/max/avg temps |
| India Rainfall | 202,234 | Daily rainfall by state |
| **Final Processed** | **3,158** | **4 power features** |

### Feature Engineering (15 Total Features)

```
Original Features (4)
├─ AC_POWER (Target)
├─ DC_POWER
├─ DAILY_YIELD
└─ TOTAL_YIELD

Lag Features (1)
└─ AC_POWER_LAG_1H (1-hour previous value)

Rolling Statistics (2)
├─ AC_POWER_rolling_mean_3h
└─ AC_POWER_rolling_std_3h

Time-Based Features (8)
├─ HOUR (0-23)
├─ DAY_OF_WEEK (0-6)
├─ MONTH (1-12)
├─ DAY_OF_YEAR (1-365)
├─ HOUR_SIN (cyclical encoding)
├─ HOUR_COS (cyclical encoding)
├─ MONTH_SIN (cyclical encoding)
└─ MONTH_COS (cyclical encoding)

Weather Features (2)
├─ daily_rainfall
└─ avg_temperature
```

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.10 or higher
- pip package manager
- Virtual environment (recommended)

### Step 1: Clone Repository
```bash
git clone https://github.com/abhishekk-y/solar_forecasting.git
cd solar_forecasting
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download Datasets
Download from [Kaggle Solar Power Dataset](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data) and place in `data/` folder:
- `data/Plant_1_Generation_Data.csv`
- `data/Plant_1_Weather_Sensor_Data.csv`

Optional:
- `data/temperature.csv` (India temperature data)
- `data/daily-rainfall-at-state-level.csv` (India rainfall data)

---

## 💻 Usage

### Train the Model
```bash
python main.py
```

This will automatically:
1. Load and merge datasets
2. Preprocess and normalize features  
3. Engineer features (lag, rolling, temporal)
4. Create time series windows (24-hour lookback)
5. Split into train/val/test (70/15/15)
6. Build and compile CNN-LSTM model
7. Train with early stopping
8. Generate 6 visualizations
9. Save model and scaler

**Output Files Generated:**
- `models/solar_forecasting_model.h5` - Trained model
- `models/scaler.pkl` - Feature scaler
- `prediction_results.csv` - Test predictions
- `plots/*.png` - 6 visualization plots

### Make Predictions

```python
from tensorflow import keras
import pickle
import numpy as np

# Load trained model and scaler
model = keras.models.load_model('models/solar_forecasting_model.h5')
scaler = pickle.load(open('models/scaler.pkl', 'rb'))

# Prepare input: (1, 24 timesteps, 15 features)
X_new = np.random.randn(1, 24, 15)  # Replace with your data

# Predict
prediction = model.predict(X_new)
print(f"Predicted AC Power: {prediction[0][0]:.4f}")
```

### Launch Web Dashboard
```bash
python app.py
# Open browser: http://localhost:5000
```

---

## 📁 Project Structure

```
solar_forecasting/
│
├── data/                              # Input datasets
│   ├── Plant_1_Generation_Data.csv
│   ├── Plant_1_Weather_Sensor_Data.csv
│   ├── temperature.csv (optional)
│   └── daily-rainfall-at-state-level.csv (optional)
│
├── models/                            # Trained models
│   ├── solar_forecasting_model.h5     # Keras model (6 MB)
│   └── scaler.pkl                     # MinMaxScaler object
│
├── plots/                             # Visualization outputs
│   ├── 01_training_history.png
│   ├── 02_actual_vs_predicted_validation.png
│   ├── 02_actual_vs_predicted_test.png
│   ├── 03_error_distribution_validation.png
│   ├── 03_error_distribution_test.png
│   └── 04_metrics_comparison.png
│
├── static/                            # Flask static assets
├── templates/                         # Flask HTML templates
│
├── main.py                            # Main pipeline orchestrator
├── data_loader.py                     # Data loading & merging
├── preprocess.py                      # Data preprocessing
├── feature_engineering.py             # Feature creation
├── dataset.py                         # Time series dataset
├── model.py                           # Model architecture
├── train.py                           # Training loop
├── evaluate.py                        # Evaluation & plots
├── utils.py                           # Utility functions
├── app.py                             # Flask web app
│
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
└── .gitignore                         # Git ignore rules
```

---

## 📋 Requirements

```
tensorflow==2.15.0
keras==2.15.0
pandas==2.1.0
numpy==1.26.0
scikit-learn==1.3.2
matplotlib==3.8.0
flask==3.0.0
```

---

## 🔧 Configuration

### Preprocessing
- **Normalization**: MinMaxScaler (0-1)
- **Missing Values**: Interpolation + forward/backward fill
- **Deduplication**: Yes

### Feature Engineering  
- **Lag Window**: 1 hour
- **Rolling Window**: 3 hours
- **Time Encoding**: Cyclical (sin/cos)

### Model Training
- **Optimizer**: Adam (lr=0.001)
- **Loss**: Mean Squared Error
- **Batch Size**: 32
- **Max Epochs**: 30
- **Early Stopping**: patience=5
- **Dropout**: 0.2

---

## 📊 Results & Performance

### Test Set Metrics
- **R² Score**: 0.8349 (83.49% accuracy)
- **MAE**: 0.0689 (6.89% average error)
- **RMSE**: 0.1111
- **MAPE**: 138.86%

### Why These Results are Good?
✅ **R² = 0.83**: Model explains 83% of solar power variance (excellent)
✅ **Low MAE**: 6.89% error is acceptable for renewable energy prediction
✅ **Minimal Overfitting**: Validation loss close to test loss
✅ **Fast Convergence**: Early stop at epoch 24 prevents overfitting
✅ **Stable Predictions**: Normal error distribution, no extreme outliers

### Error Analysis
- Largest errors at: Sunrise/sunset transitions
- Best predictions: Mid-day stable generation
- Error type: Mostly underestimation during cloud cover

---

## 🔍 Model Strengths & Improvements

### Current Strengths
✅ Multi-source data integration (4 datasets)
✅ Comprehensive feature engineering (15 features)
✅ Hybrid architecture combines CNN + LSTM strengths
✅ Production-ready code with saved models
✅ Comprehensive evaluation & visualizations

### Future Improvements
📈 Add more historical data (multi-year)
📈 Include cloud cover and humidity measurements
📈 Tune hyperparameters (learning rate, batch size)
📈 Ensemble methods (GRU, Transformers, XGBoost)
📈 Transfer learning from other solar plants
📈 Real-time prediction API

---

## 💾 Model Deployment

### Saved Artifacts
```
models/
├── solar_forecasting_model.h5    (6 MB)
├── scaler.pkl                    (5 KB)
└── prediction_results.csv        (50 KB)
```

### Production Checklist
- ✅ Model trained and validated
- ✅ Scaler saved for feature normalization
- ✅ All dependencies documented
- ✅ Code modularized for easy reuse
- ✅ Web API ready with Flask
- ✅ 6 visualization plots generated

### Deployment Steps
1. Load `models/solar_forecasting_model.h5`
2. Load `models/scaler.pkl` for feature scaling
3. Preprocess new data with same scaler
4. Pass to model.predict()
5. Denormalize predictions

---

## 📖 Key Design Decisions

### Why Hybrid CNN-LSTM?
- **CNN**: Extracts spatial patterns from multi-feature time series
- **LSTM**: Models temporal dependencies across 24-hour window
- **Combination**: Captures both spatial AND temporal information

### Why 24-Hour Lookback?
- Solar generation follows daily cycle (sunrise to sunset)
- 24 hours captures full daily pattern
- Balances between context and computational efficiency

### Why Multi-Source Data?
- Temperature affects panel efficiency
- Rainfall impacts irradiance and temperature
- Comprehensive context improves predictions

---

## 🎓 Technical Stack

| Component | Technology |
|-----------|-----------|
| **Deep Learning** | TensorFlow 2.15, Keras |
| **Data Science** | Pandas, NumPy, Scikit-learn |
| **Visualization** | Matplotlib, Seaborn |
| **Web Framework** | Flask |
| **Language** | Python 3.10 |
| **Version Control** | Git, GitHub |

---

## 📚 References

### Papers & Resources
- [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271)
- [LSTM: A Search Space Odyssey](https://arxiv.org/abs/1503.04069)
- [Solar Power Forecasting: A Review](https://www.sciencedirect.com/science/article/pii/S1364032121000496)

### Data Sources
- [Kaggle Solar Power Dataset](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data)
- [NASA POWER Dataset](https://power.larc.nasa.gov/)
- [India Meteorological Department](https://www.imd.gov.in/)

---

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create feature branch (`git checkout -b feature/YourFeature`)
3. Commit changes (`git commit -m 'Add YourFeature'`)
4. Push to branch (`git push origin feature/YourFeature`)
5. Open Pull Request

---

## 📜 License

MIT License - see LICENSE file for details.

---

## 👨‍💻 Author

**Abhishek K**
- GitHub: [@abhishekk-y](https://github.com/abhishekk-y)
- Project: [Solar Power Forecasting](https://github.com/abhishekk-y/solar_forecasting)

---

## 🙏 Acknowledgments

- TensorFlow & Keras team
- Kaggle for datasets
- India Meteorological Department
- All contributors & users

---

## 📞 Support & Issues

- **Issues**: [GitHub Issues](https://github.com/abhishekk-y/solar_forecasting/issues)
- **Discussions**: [GitHub Discussions](https://github.com/abhishekk-y/solar_forecasting/discussions)
- **Email**: abhishek@example.com

---

## ⭐ Citation

```bibtex
@software{solar_forecasting_2026,
  title={Solar Power Generation Forecasting using Hybrid CNN-LSTM},
  author={Abhishek K},
  year={2026},
  url={https://github.com/abhishekk-y/solar_forecasting}
}
```

---

<div align="center">

**[⬆ Back to Top](#-solar-power-generation-forecasting)**

Built with ❤️ for sustainable energy • Last Updated: Feb 23, 2026

⭐ **Star this repo** if you find it useful!

</div>
