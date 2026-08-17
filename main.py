import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pyod.models.lof import LOF
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

MODEL_PATH = "best_rf_model.pkl"
METRICS_PATH = "metrics.json"
CLASS_DIST_PATH = "class_distribution.png"
CORR_MATRIX_PATH = "correlation_matrix.png"

app = FastAPI(title="Fraud Detector API")
model = None


class PredictionRequest(BaseModel):
    features: list[float]


class PredictionResponse(BaseModel):
    prediction: int


def _metrics_for(y_true, y_pred):
    report = classification_report(
        y_true, y_pred, output_dict=True, zero_division=0
    )
    accuracy_percent = round(float(report["accuracy"]) * 100, 2)
    report["accuracy"] = accuracy_percent
    return {
        "accuracy": f"{accuracy_percent}%",
        "report": report,
        "auc_roc": float(roc_auc_score(y_true, y_pred)),
    }


def artifacts_exist():
    return all(
        os.path.exists(path)
        for path in (MODEL_PATH, METRICS_PATH, CLASS_DIST_PATH, CORR_MATRIX_PATH)
    )


def train_and_save_model():
    data = pd.read_csv("creditcard.csv")

    data["Normalized_Amount"] = StandardScaler().fit_transform(
        data["Amount"].values.reshape(-1, 1)
    )
    data = data.drop(["Time", "Amount"], axis=1)

    X = data.drop("Class", axis=1)
    y = data["Class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    sns.countplot(x="Class", data=data)
    plt.title("Class Distribution")
    plt.savefig(CLASS_DIST_PATH)
    plt.close()

    correlation_matrix = data.corr()
    plt.figure(figsize=(12, 9))
    sns.heatmap(correlation_matrix, annot=False, cmap="coolwarm", linewidths=0.5)
    plt.title("Correlation Matrix")
    plt.savefig(CORR_MATRIX_PATH)
    plt.close()

    iso_forest = IsolationForest(contamination=0.01, random_state=42)
    iso_forest.fit(X_train)
    y_pred_test_iso = iso_forest.predict(X_test)
    y_pred_test_iso = [1 if x == -1 else 0 for x in y_pred_test_iso]

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    lof = LOF(contamination=0.01)
    lof.fit(X_train)
    y_pred_test_lof = lof.predict(X_test)

    metrics = {
        "isolation_forest": _metrics_for(y_test, y_pred_test_iso),
        "random_forest": _metrics_for(y_test, y_pred_rf),
        "lof": _metrics_for(y_test, y_pred_test_lof),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2, default=float)

    joblib.dump(rf, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH} and metrics to {METRICS_PATH}")


def load_trained_model():
    global model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "No trained model found. Run `python start.py` first to train and save artifacts."
        )
    model = joblib.load(MODEL_PATH)
    return model


@app.on_event("startup")
def on_startup():
    load_trained_model()


@app.get("/metrics")
def get_metrics():
    if not os.path.exists(METRICS_PATH):
        raise HTTPException(
            status_code=404,
            detail="metrics.json not found. Run `python start.py` to train first.",
        )
    with open(METRICS_PATH) as f:
        return json.load(f)


@app.get("/plots/class-distribution")
def class_distribution_plot():
    if not os.path.exists(CLASS_DIST_PATH):
        raise HTTPException(status_code=404, detail="Plot not found. Train first.")
    return FileResponse(CLASS_DIST_PATH, media_type="image/png")


@app.get("/plots/correlation-matrix")
def correlation_matrix_plot():
    if not os.path.exists(CORR_MATRIX_PATH):
        raise HTTPException(status_code=404, detail="Plot not found. Train first.")
    return FileResponse(CORR_MATRIX_PATH, media_type="image/png")


@app.post("/predict", response_model=PredictionResponse)
def predict(request_data: PredictionRequest):
    prediction = model.predict([request_data.features])
    return PredictionResponse(prediction=int(prediction[0]))
