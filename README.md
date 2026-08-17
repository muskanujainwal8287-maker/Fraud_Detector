# Credit Card Fraud Detection

Detects fraudulent credit-card transactions with Isolation Forest, Random Forest, and LOF, then serves the trained Random Forest through a FastAPI app.

## Features

- Preprocessing of the Kaggle credit-card dataset
- Model comparison (Isolation Forest, Random Forest, LOF)
- Saved metrics and plots for Swagger
- REST API with `/predict`, `/metrics`, and plot endpoints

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
| POST | `/predict` | Fraud prediction from feature values |
| GET | `/metrics` | Saved model accuracy and reports |
| GET | `/plots/class-distribution` | Class-balance chart |
| GET | `/plots/correlation-matrix` | Feature correlation heatmap |

## Tech stack

Python, scikit-learn, PyOD, FastAPI, Uvicorn
