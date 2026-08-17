# Credit Card Fraud Detection

This project aims to develop a fraud detection system using machine learning to analyze credit card transaction data. The process starts with data preprocessing, where transaction amounts are normalized and irrelevant features such as time are removed to streamline the dataset. After preparing the data, Isolation Forest, Random Forest, and Local Outlier Factor (LOF) are trained to detect fraud, and each model is evaluated using classification reports, accuracy, and AUC-ROC scores. The best-performing model, Random Forest, is saved with joblib so it can be reused without retraining. Training results, including metrics and plots, are stored and served through the API instead of being recalculated on every request. For practical use, a FastAPI application provides Swagger documentation so users can view model accuracy and evaluation charts. This project combines data preprocessing, model training, evaluation, and API deployment into an end-to-end fraud detection system.

## Features

- Preprocessing of the Kaggle credit-card dataset
- Model comparison (Isolation Forest, Random Forest, LOF)
- Saved metrics and plots for Swagger
- REST API with `/metrics` and plot endpoints

## Setup

1. Download [creditcard.csv](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into this folder.
2. Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

3. Start the API (trains once if the model is missing):

```powershell
.\.venv\Scripts\python.exe start.py
```

4. Open http://127.0.0.1:8080/docs (not `0.0.0.0`).

## API

| Method | Path | Description |
|--------|------|-------------|
| GET | `/metrics` | Saved model accuracy and reports |
| GET | `/plots/class-distribution` | Class-balance chart |
| GET | `/plots/correlation-matrix` | Feature correlation heatmap |

## Tech stack

Python, scikit-learn, PyOD, FastAPI, Uvicorn
