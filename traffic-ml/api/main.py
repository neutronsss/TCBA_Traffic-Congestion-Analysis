"""
Traffic ML API — FastAPI
========================
Endpoints:
  POST /predict/regressor   → Prediksi traffic_index_next_observation (float)
  POST /predict/classifier  → Klasifikasi status kemacetan (Lancar/Sedang/Padat)
  POST /predict/kmeans      → Cluster kota berdasarkan traffic (0/1/2)

Jalankan:
  uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Traffic ML API",
    description="API untuk prediksi traffic index, klasifikasi kemacetan, dan clustering kota.",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Load Models
# ---------------------------------------------------------------------------
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

try:
    regressor     = joblib.load(os.path.join(MODEL_DIR, "xgboost_regressor.pkl"))
    classifier    = joblib.load(os.path.join(MODEL_DIR, "xgboost_classifier.pkl"))
    label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    kmeans_model  = joblib.load(os.path.join(MODEL_DIR, "kmeans_model.pkl"))
    kmeans_scaler = joblib.load(os.path.join(MODEL_DIR, "kmeans_scaler.pkl"))
    print("✅ Semua model berhasil dimuat.")
except FileNotFoundError as e:
    raise RuntimeError(
        f"Model tidak ditemukan: {e}\n"
        f"Pastikan file .pkl ada di folder: {MODEL_DIR}"
    )

# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------

class RegressorInput(BaseModel):
    avg_traffic_index: float            = Field(..., example=35.5)
    avg_traffic_index_week_ago: float   = Field(..., example=33.2)
    avg_jams_count: float               = Field(..., example=12.0)
    avg_jams_delay: float               = Field(..., example=180.5)
    avg_mins_delay: float               = Field(..., example=4.3)
    avg_travel_time_live: float         = Field(..., example=22.1)
    avg_travel_time_historic: float     = Field(..., example=20.0)
    avg_traffic_index_change: float     = Field(..., example=1.2)
    total_observations: float           = Field(..., example=50.0)
    lag_1: float                        = Field(..., example=34.0)
    lag_2: float                        = Field(..., example=33.5)
    lag_3: float                        = Field(..., example=32.8)
    hour: int                           = Field(..., ge=0, le=23, example=8)
    day_of_week: int                    = Field(..., ge=0, le=6, example=1)


class ClassifierInput(BaseModel):
    avg_traffic_index_week_ago: float = Field(..., example=33.2)
    avg_jams_count: float = Field(..., example=12.0)
    avg_jams_delay: float = Field(..., example=180.5)
    avg_mins_delay: float = Field(..., example=4.3)
    avg_travel_time_live: float = Field(..., example=22.1)
    avg_travel_time_historic: float = Field(..., example=20.0)
    total_observations: float = Field(..., example=50.0)
    lag_1: float = Field(..., example=34.0)
    lag_2: float = Field(..., example=33.5)
    lag_3: float = Field(..., example=32.8)
    hour: int = Field(..., ge=0, le=23, example=8)
    day_of_week: int = Field(..., ge=0, le=6, example=1)


class KMeansInput(BaseModel):
    avg_traffic_index: float            = Field(..., example=35.5)
    avg_jams_count: float               = Field(..., example=12.0)
    avg_jams_delay: float               = Field(..., example=180.5)
    avg_mins_delay: float               = Field(..., example=4.3)
    avg_travel_time_live: float         = Field(..., example=22.1)
    avg_travel_time_historic: float     = Field(..., example=20.0)
    avg_traffic_index_change: float     = Field(..., example=1.2)

# ---------------------------------------------------------------------------
# Response Schemas
# ---------------------------------------------------------------------------

class RegressorResponse(BaseModel):
    traffic_index_next_observation: float
    model: str = "XGBoost Regressor"

class ClassifierResponse(BaseModel):
    traffic_status: str
    traffic_status_encoded: int
    model: str = "XGBoost Classifier"

class KMeansResponse(BaseModel):
    cluster: int
    model: str = "K-Means (k=3)"

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "Traffic ML API is running 🚦"}


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "models_loaded": ["xgboost_regressor", "xgboost_classifier", "kmeans"],
    }


@app.post("/predict/regressor", response_model=RegressorResponse, tags=["Prediction"])
def predict_regressor(data: RegressorInput):
    """
    Prediksi traffic index pada observasi berikutnya (nilai kontinu).
    """
    try:
        features = np.array([[
            data.avg_traffic_index,
            data.avg_traffic_index_week_ago,
            data.avg_jams_count,
            data.avg_jams_delay,
            data.avg_mins_delay,
            data.avg_travel_time_live,
            data.avg_travel_time_historic,
            data.avg_traffic_index_change,
            data.total_observations,
            data.lag_1,
            data.lag_2,
            data.lag_3,
            data.hour,
            data.day_of_week,
        ]])
        prediction = float(regressor.predict(features)[0])
        return RegressorResponse(traffic_index_next_observation=round(prediction, 4))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/classifier", response_model=ClassifierResponse, tags=["Prediction"])
def predict_classifier(data: ClassifierInput):
    """
    Klasifikasi status kemacetan: Lancar / Sedang / Padat.
    """
    try:
        features = np.array([[
            data.avg_traffic_index_week_ago,
            data.avg_jams_count,
            data.avg_jams_delay,
            data.avg_mins_delay,
            data.avg_travel_time_live,
            data.avg_travel_time_historic,
            data.total_observations,
            data.lag_1,
            data.lag_2,
            data.lag_3,
            data.hour,
            data.day_of_week,
        ]])

        encoded_pred = int(classifier.predict(features)[0])
        label = label_encoder.inverse_transform([encoded_pred])[0]

        return ClassifierResponse(
            traffic_status=label,
            traffic_status_encoded=encoded_pred,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/kmeans", response_model=KMeansResponse, tags=["Prediction"])
def predict_kmeans(data: KMeansInput):
    """
    Tentukan cluster kota berdasarkan rata-rata traffic (0 = rendah, 1 = menengah, 2 = tinggi).
    """
    try:
        features = np.array([[
            data.avg_traffic_index,
            data.avg_jams_count,
            data.avg_jams_delay,
            data.avg_mins_delay,
            data.avg_travel_time_live,
            data.avg_travel_time_historic,
            data.avg_traffic_index_change,
        ]])
        scaled   = kmeans_scaler.transform(features)
        cluster  = int(kmeans_model.predict(scaled)[0])
        return KMeansResponse(cluster=cluster)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
