"""
Bike Rental Demand Prediction - Model Training Script
=====================================================
This script trains a LightGBM model for bike rental demand prediction
and saves the trained model along with feature columns for deployment.

Author: Shashank
Date: 2026-01-22
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from lightgbm import LGBMRegressor
import warnings
warnings.filterwarnings('ignore')


def load_and_preprocess_data(filepath: str) -> tuple:
    """
    Load and preprocess the bike rental dataset.
    
    Args:
        filepath: Path to the CSV data file
        
    Returns:
        Tuple of (X, y, feature_columns)
    """
    print("📂 Loading dataset...")
    df = pd.read_csv(filepath)
    
    # Handle missing values in 'hum' column (replace '?' with median)
    if df['hum'].dtype == 'object':
        df['hum'] = pd.to_numeric(df['hum'], errors='coerce')
        df['hum'].fillna(df['hum'].median(), inplace=True)
    
    # Convert year column to numeric if needed
    if df['yr'].dtype == 'object':
        df['yr'] = df['yr'].apply(lambda x: 2011 if '2011' in str(x) else 2012)
    
    # One-hot encode categorical columns
    categorical_cols = ['season', 'holiday', 'workingday', 'weathersit']
    for col in categorical_cols:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col)
            df = pd.concat([df, dummies], axis=1)
    
    # Selected features based on feature importance analysis
    selected_features = [
        'hr', 'temp', 'yr', 
        'hum', 'atemp', 'mnth', 'weekday', 'windspeed'
    ]
    
    # Add one-hot encoded features if they exist
    workingday_cols = [col for col in df.columns if 'workingday_' in col]
    selected_features.extend(workingday_cols[:2])  # Take first 2 workingday columns
    
    # Filter features that exist in dataframe
    available_features = [f for f in selected_features if f in df.columns]
    
    print(f"✅ Using {len(available_features)} features: {available_features}")
    
    X = df[available_features]
    y = df['cnt']
    
    return X, y, available_features


def train_model(X_train, y_train) -> LGBMRegressor:
    """
    Train a LightGBM Regressor model.
    
    Args:
        X_train: Training features
        y_train: Training target
        
    Returns:
        Trained LGBMRegressor model
    """
    print("\n🚀 Training LightGBM model...")
    
    model = LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=-1,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    )
    
    model.fit(X_train, y_train)
    print("✅ Model training completed!")
    
    return model


def evaluate_model(model, X_test, y_test) -> dict:
    """
    Evaluate model performance on test set.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        
    Returns:
        Dictionary of evaluation metrics
    """
    print("\n📊 Evaluating model performance...")
    
    y_pred = model.predict(X_test)
    
    metrics = {
        'MAE': mean_absolute_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'R2': r2_score(y_test, y_pred)
    }
    
    print(f"   • MAE:  {metrics['MAE']:.4f}")
    print(f"   • RMSE: {metrics['RMSE']:.4f}")
    print(f"   • R²:   {metrics['R2']:.4f}")
    
    return metrics


def save_model(model, feature_columns: list, save_dir: str = 'models'):
    """
    Save the trained model and feature columns.
    
    Args:
        model: Trained model
        feature_columns: List of feature names
        save_dir: Directory to save files
    """
    print(f"\n💾 Saving model to '{save_dir}/' directory...")
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(save_dir, 'lightgbm_model.pkl')
    joblib.dump(model, model_path)
    print(f"   ✅ Model saved: {model_path}")
    
    # Save feature columns
    features_path = os.path.join(save_dir, 'feature_columns.pkl')
    joblib.dump(feature_columns, features_path)
    print(f"   ✅ Features saved: {features_path}")
    
    # Save model metadata
    metadata = {
        'model_type': 'LGBMRegressor',
        'n_features': len(feature_columns),
        'feature_names': feature_columns,
        'training_date': '2026-01-22'
    }
    metadata_path = os.path.join(save_dir, 'model_metadata.pkl')
    joblib.dump(metadata, metadata_path)
    print(f"   ✅ Metadata saved: {metadata_path}")


def main():
    """Main function to orchestrate model training pipeline."""
    print("=" * 60)
    print("🚲 BIKE RENTAL DEMAND PREDICTION - MODEL TRAINING")
    print("=" * 60)
    
    # Check if data file exists
    data_file = 'bike_sharing.csv'  # Update with actual data path
    
    # Try to find the data file
    possible_paths = [
        'bike_sharing.csv',
        'hour.csv',
        'data/hour.csv',
        'data/bike_sharing.csv'
    ]
    
    data_path = None
    for path in possible_paths:
        if os.path.exists(path):
            data_path = path
            break
    
    if data_path is None:
        print("\n⚠️  Data file not found. Please provide the bike sharing dataset.")
        print("   Expected files: bike_sharing.csv or hour.csv")
        print("\n📥 Download from: https://archive.ics.uci.edu/ml/datasets/bike+sharing+dataset")
        return
    
    # Load and preprocess data
    X, y, feature_columns = load_and_preprocess_data(data_path)
    
    # Split data
    print("\n📊 Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"   • Training samples: {len(X_train)}")
    print(f"   • Test samples: {len(X_test)}")
    
    # Train model
    model = train_model(X_train, y_train)
    
    # Evaluate model
    metrics = evaluate_model(model, X_test, y_test)
    
    # Save model
    save_model(model, feature_columns)
    
    print("\n" + "=" * 60)
    print("✅ MODEL TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\n📁 Generated files:")
    print("   • models/lightgbm_model.pkl")
    print("   • models/feature_columns.pkl")
    print("   • models/model_metadata.pkl")
    print("\n🚀 Ready for deployment with Streamlit!")


if __name__ == "__main__":
    main()
