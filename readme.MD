# Weather Forecast Challenge - Instituto Tecgraf PUC-RIO

This repository contains a solution for the Weather Forecast Challenge proposed by **Instituto Tecgraf (PUC-RIO)**. The objective is to predict hourly temperature and rain for a period of one year based on 10 years of historical meteorological data.

## 📋 Challenge Overview

The challenge consists of developing a predictive model capable of generating a `PREVISAO.CSV` file with the following specifications:
- **Scope**: 1 full year of hourly forecasts (8760+ rows).
- **Variables**: `temperature` (°C) and `rain` (mm).
- **Input**: `HISTORICO.csv`, containing 10 years of hourly data with multiple meteorological variables (humidity, pressure, wind speed, etc.).

## 🚀 Solution Architecture

The solution is implemented in the Jupyter Notebook `notebook-ml-tabular-lightgbm.ipynb`, utilizing a **Tabular Machine Learning** approach with the **LightGBM** algorithm.

### 1. Data Preprocessing & Cleaning
- **Time Reindexing**: Ensuring a continuous hourly sequence, filling gaps in the time series.
- **Physical Bounds Clipping**: Enforcing consistency (e.g., humidity between 0-100%, rain ≥ 0).
- **Handling Missing Values**: Time-based interpolation for continuous variables and forward-filling for categorical/directional data.
- **Outlier Treatment**: Winsorization and clipping to remove sensor noise without losing extreme event information.

### 2. Feature Engineering
- **Temporal Features**: Hour of day, day of week, and month (encoded Cyclically using Sine/Cosine).
- **Historical Lags**: Using previous values (lags) and rolling statistics (mean, std) to capture trends and seasonality.
- **Seasonal Baseline**: Temperature prediction is focused on the **residuals** relative to a seasonal naive baseline.

### 3. Modeling: LightGBM
Two distinct regression models were trained:
- **Temperature Model**: A standard `LGBMRegressor` optimized for Mean Absolute Error (MAE).
- **Precipitation Model**:
    - Trained on `log1p(rain)` to handle the skewed distribution.
    - **Sparsity Calibration**: Since rain is sparse (mostly zeros), a probability-based cutoff (`eps`) was calibrated to match the historical frequency of rain events, avoiding over-prediction of "trace" rainfall.

### 4. Validation Strategy
- **Time Series Split**: The last year of historical data was reserved for "backtesting" (validation) to prevent data leakage and simulate real-world usage.

## 🌍 Climate Case Study: Location Inference
An interesting component of this analysis was the inference of the geographic origin of the data. Based on solar cycles, pressure levels (~1,600m altitude), and precipitation patterns (summer monsoon), the data is highly consistent with the climate of **Guadalajara, Mexico** (Köppen Cwa/Cwb). This insight helped refine the seasonal baselines.

## 🛠️ Requirements

To run the notebook, you will need:
- Python 3.8+
- LightGBM
- Pandas
- Numpy
- Scikit-learn
- Matplotlib/Seaborn (for EDA)

```bash
pip install lightgbm pandas numpy scikit-learn matplotlib seaborn
```

## 📈 Results and Metrics
The model performance was evaluated using **MAE** and **RMSE**. The use of LightGBM outperformed basic seasonal baselines, particularly in capturing the non-linear relationship between pressure, humidity, and rainfall onset.

---
*Developed as part of the selective process for Instituto Tecgraf - PUC-RIO. Although being approved, the process was cancelled due to lack of funding. I'm sharing this code as a portfolio piece.*
