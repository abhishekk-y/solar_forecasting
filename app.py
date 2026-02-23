"""
Flask Web Dashboard for Solar Power Forecasting
Beautiful interactive visualizations and results display
"""

import os
import json
import base64
from io import BytesIO
import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify, request, send_file
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path

app = Flask(__name__, template_folder='templates', static_folder='static')

# Global variables for storing data
model_results = {}
training_data = {}


def load_results():
    """Load saved results from files"""
    global model_results, training_data
    
    results = {}
    
    # Try to load prediction results CSV
    results_csv_path = 'plots/prediction_results.csv'
    if os.path.exists(results_csv_path):
        results['predictions'] = pd.read_csv(results_csv_path)
    
    # Check which plots exist
    results['plots'] = {}
    plots_dir = 'plots'
    if os.path.exists(plots_dir):
        for file in os.listdir(plots_dir):
            if file.endswith('.png'):
                results['plots'][file] = os.path.join(plots_dir, file)
    
    return results


def encode_image_to_base64(image_path):
    """Convert image to base64 for embedding in HTML"""
    if not os.path.exists(image_path):
        return None
    
    with open(image_path, 'rb') as img_file:
        return base64.b64encode(img_file.read()).decode('utf-8')


@app.route('/')
def index():
    """Home page"""
    load_results()
    return render_template('index.html')


@app.route('/api/summary')
def get_summary():
    """Get model summary and metrics"""
    results = load_results()
    
    summary = {
        'project_name': 'Solar Power Generation Forecasting',
        'model_type': 'Hybrid CNN-LSTM',
        'plots_generated': len(results.get('plots', {})),
        'has_predictions': 'predictions' in results
    }
    
    return jsonify(summary)


@app.route('/api/plots')
def get_plots():
    """Get all generated plots as base64"""
    results = load_results()
    plots_data = {}
    
    for plot_name, plot_path in results.get('plots', {}).items():
        img_base64 = encode_image_to_base64(plot_path)
        if img_base64:
            plots_data[plot_name] = {
                'name': plot_name.replace('.png', '').replace('_', ' ').title(),
                'data': img_base64,
                'type': 'image/png'
            }
    
    return jsonify(plots_data)


@app.route('/api/predictions')
def get_predictions():
    """Get prediction results"""
    results = load_results()
    
    if 'predictions' not in results:
        return jsonify({'error': 'No predictions available'}), 404
    
    df = results['predictions']
    
    # Calculate statistics
    stats = {
        'total_predictions': len(df),
        'mae': float(df['Absolute_Error'].mean()),
        'rmse': float(np.sqrt(np.mean(df['Error']**2))),
        'max_error': float(df['Absolute_Error'].max()),
        'min_error': float(df['Absolute_Error'].min()),
    }
    
    # Get sample predictions
    sample = df.head(10).to_dict('records')
    
    return jsonify({
        'statistics': stats,
        'samples': sample,
        'total_records': len(df)
    })


@app.route('/api/metrics')
def get_metrics():
    """Get detailed metrics"""
    results = load_results()
    
    if 'predictions' not in results:
        return jsonify({'error': 'No predictions available'}), 404
    
    df = results['predictions']
    
    metrics = {
        'MAE': float(df['Absolute_Error'].mean()),
        'RMSE': float(np.sqrt(np.mean(df['Error']**2))),
        'Max_Error': float(df['Absolute_Error'].max()),
        'Min_Error': float(df['Absolute_Error'].min()),
        'Mean_Actual': float(df['Actual_Power'].mean()),
        'Mean_Predicted': float(df['Predicted_Power'].mean()),
        'Std_Actual': float(df['Actual_Power'].std()),
        'Std_Predicted': float(df['Predicted_Power'].std()),
    }
    
    return jsonify(metrics)


@app.route('/dashboard')
def dashboard():
    """Full dashboard view"""
    return render_template('dashboard.html')


@app.route('/download/results')
def download_results():
    """Download prediction results CSV"""
    results_path = 'plots/prediction_results.csv'
    if not os.path.exists(results_path):
        return 'File not found', 404
    
    return send_file(results_path, as_attachment=True, download_name='predictions.csv')


@app.route('/download/model')
def download_model():
    """Download trained model"""
    model_path = 'models/solar_forecasting_model.h5'
    if not os.path.exists(model_path):
        return 'Model not found', 404
    
    return send_file(model_path, as_attachment=True, download_name='model.h5')


if __name__ == '__main__':
    print("="*60)
    print("  Solar Power Forecasting - Web Dashboard")
    print("="*60)
    print(f"\n  Flask app running...")
    print(f"  Open browser to: http://localhost:5000")
    print(f"  Dashboard: http://localhost:5000/dashboard")
    print(f"\n  Press Ctrl+C to stop")
    print("="*60)
    
    app.run(debug=True, host='localhost', port=5000)
