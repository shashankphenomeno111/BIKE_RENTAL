# 🚲 Bike Rental Demand Prediction System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-9ACD32?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)

**An AI-powered bike rental demand forecasting system with an advanced interactive dashboard**

[Features](#-features) • [Demo](#-demo) • [Installation](#-installation) • [Usage](#-usage) • [Model](#-model-architecture) • [Deployment](#-deployment)

</div>

---

## 📋 Overview

This project implements a complete machine learning pipeline for predicting bike rental demand using historical data from a bike-sharing system. The system achieves **94% accuracy (R² score)** using a LightGBM model and provides an intuitive Streamlit dashboard for real-time predictions and data exploration.

### 🎯 Problem Statement

Bike-sharing systems need accurate demand forecasting to:
- Optimize bike distribution across stations
- Plan maintenance schedules
- Allocate resources efficiently
- Improve customer satisfaction

---

## ✨ Features

### 🔮 **Prediction Engine**
- Real-time demand prediction with confidence levels
- Interactive sliders for parameter input
- Visual demand gauge indicator
- What-if scenario analysis

### 📊 **Data Explorer**
- Interactive visualizations with Plotly
- Hourly, daily, and seasonal pattern analysis
- Weather impact assessment
- Feature correlation heatmaps

### 📈 **Model Performance Dashboard**
- Multi-model comparison (RF, XGBoost, LightGBM)
- Feature importance visualization
- Error metrics analysis
- Model insights and recommendations

### 📁 **Batch Prediction**
- CSV file upload for bulk predictions
- Downloadable results
- Prediction distribution visualization

### 🎨 **Modern UI/UX**
- Glassmorphism design effects
- Animated KPI cards
- Dark/Light theme toggle
- Responsive layout

---

## 📊 Demo

### Dashboard Preview

```
🏠 Home Page          → Key KPIs, hourly patterns, weather impact
🔮 Prediction Center  → Interactive prediction with sliders
📊 Data Explorer      → EDA visualizations and correlations
📈 Model Performance  → Compare models, feature importance
📁 Batch Prediction   → Upload CSV for bulk predictions
```

---

## 🛠️ Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Quick Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/bike-rental-prediction.git
cd bike-rental-prediction

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the application
streamlit run app.py
```

### Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| streamlit | ≥1.28 | Dashboard framework |
| pandas | ≥2.0 | Data manipulation |
| numpy | ≥1.24 | Numerical operations |
| scikit-learn | ≥1.3 | ML utilities |
| lightgbm | ≥4.0 | Gradient boosting model |
| plotly | ≥5.18 | Interactive visualizations |
| joblib | ≥1.3 | Model persistence |

---

## 🚀 Usage

### 1. Train the Model

```bash
# Place your data file (bike_sharing.csv or hour.csv) in the project root
python train_model.py
```

Output:
```
🚲 BIKE RENTAL DEMAND PREDICTION - MODEL TRAINING
📂 Loading dataset...
✅ Using 10 features
📊 Splitting data (80% train, 20% test)
🚀 Training LightGBM model...
📊 Model Performance:
   • MAE:  26.40
   • RMSE: 43.71
   • R²:   0.94
💾 Model saved to 'models/' directory
```

### 2. Launch Dashboard

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

### 3. Make Predictions

**Single Prediction:**
1. Navigate to "🔮 Predict" page
2. Adjust input sliders (hour, temperature, etc.)
3. Click "🚀 Predict Demand"

**Batch Prediction:**
1. Navigate to "📁 Batch Prediction" page
2. Upload CSV file with required columns
3. Download predictions

---

## 🧠 Model Architecture

```mermaid
flowchart LR
    A[Raw Data] --> B[Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Train/Test Split]
    D --> E[LightGBM Training]
    E --> F[Model Evaluation]
    F --> G[Model Persistence]
    G --> H[Streamlit App]
```

### Feature Engineering

| Feature | Type | Description |
|---------|------|-------------|
| `hr` | Numeric | Hour of day (0-23) |
| `temp` | Numeric | Normalized temperature |
| `yr` | Numeric | Year (2011/2012) |
| `hum` | Numeric | Normalized humidity |
| `atemp` | Numeric | Normalized feels-like temperature |
| `mnth` | Numeric | Month (1-12) |
| `weekday` | Numeric | Day of week (0-6) |
| `windspeed` | Numeric | Normalized wind speed |
| `workingday` | Binary | Working day indicator |

### Model Performance Comparison

| Model | MAE | RMSE | R² Score |
|-------|-----|------|----------|
| Random Forest | 27.50 | 46.20 | 0.932 |
| Tuned RF | 26.80 | 44.50 | 0.937 |
| XGBoost | 26.04 | 43.75 | 0.940 |
| **LightGBM** | **26.40** | **43.71** | **0.940** |

### Feature Importance

```
Hour of Day      ████████████████████████████████ 61.3%
Temperature      ██████                           11.6%
Year             ████                              8.0%
Working Day      ███                               5.7%
Humidity         ██                                2.7%
Feels Like Temp  ██                                2.5%
Month            █                                 1.6%
Weekday          █                                 1.3%
Wind Speed       █                                 1.0%
```

---

## 🐳 Deployment

### Docker Deployment

```bash
# Build the Docker image
docker build -t bike-rental-app .

# Run the container
docker run -p 8501:8501 bike-rental-app
```

### Cloud Deployment

**Streamlit Cloud:**
1. Push code to GitHub
2. Connect to [share.streamlit.io](https://share.streamlit.io)
3. Deploy from repository

**Heroku:**
```bash
# Create Procfile
echo "web: streamlit run app.py --server.port $PORT" > Procfile

# Deploy
heroku create bike-rental-app
git push heroku main
```

---

## 📁 Project Structure

```
BIKE_RENTAL/
├── 📄 app.py                 # Streamlit dashboard
├── 📄 train_model.py         # Model training script
├── 📄 requirements.txt       # Python dependencies
├── 📄 Dockerfile            # Docker configuration
├── 📄 README.md             # Documentation
├── 📓 Bike Rental.ipynb     # Jupyter notebook (analysis)
├── 📂 models/               # Saved model files
│   ├── lightgbm_model.pkl
│   ├── feature_columns.pkl
│   └── model_metadata.pkl
└── 📂 data/                 # Dataset (optional)
    └── bike_sharing.csv
```

---

## 📈 Dataset

The model is trained on the [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/ml/datasets/bike+sharing+dataset) containing:

- **17,379** hourly records
- **2 years** of data (2011-2012)
- **17 features** including weather, time, and seasonal data

### Target Variable
- `cnt`: Total bike rentals per hour (casual + registered)

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 📧 Contact

**Shashank** - [GitHub](https://github.com/shashank)

---

<div align="center">

**⭐ Star this repo if you found it helpful!**

Made with ❤️ and Python

</div>
