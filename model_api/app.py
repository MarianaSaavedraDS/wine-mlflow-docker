# app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import joblib
import pandas as pd
import os
import json

# --- Paths from environment variables (with defaults for local dev) ---
MODEL_PATH = os.getenv("MODEL_PATH", "model.pkl")
FEATURE_ORDER_PATH = os.getenv("FEATURE_ORDER_PATH", "features.json")

app = FastAPI(
    title="Wine Quality Prediction API",  # top of Swagger
    description="Predict wine quality using the trained ML model",
    version="1.0.0",
    docs_url="/docs",       # optional, default is /docs
    redoc_url="/redoc"      # optional, default is /redoc
)


# --- Define feature schema explicitly ---
class WineFeatures(BaseModel):
    alcohol: float
    density: float
    volatile_acidity: float
    chlorides: float
    citric_acid: float

class SingleRequest(BaseModel):
    features: WineFeatures

class BatchRequest(BaseModel):
    inputs: List[WineFeatures]

# Globals
model = None
feature_order = None

@app.on_event("startup")
def load_model_and_features():
    """Load model and feature order at startup"""
    global model, feature_order

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model not found at {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    # Try to infer feature order from model metadata
    if hasattr(model, "feature_names_in_"):
        feature_order = list(model.feature_names_in_)

    # If a features.json exists, prefer that
    if os.path.exists(FEATURE_ORDER_PATH):
        try:
            with open(FEATURE_ORDER_PATH, "r") as f:
                feature_order = json.load(f)
                if not isinstance(feature_order, list):
                    feature_order = None
        except Exception:
            feature_order = None

def _make_dataframe_from_features(features: WineFeatures) -> pd.DataFrame:
    """Convert WineFeatures object to DataFrame, enforcing feature order if available"""
    sample_dict = features.dict()
    if feature_order:
        row = [sample_dict.get(f, None) for f in feature_order]
        df = pd.DataFrame([row], columns=feature_order)
    else:
        df = pd.DataFrame([sample_dict])
    return df

@app.get("/health", summary="Check API health", tags=["General"])
def health():
    return {"status": "ok"}


@app.post("/predict", summary="Predict wine quality", tags=["Prediction"])
def predict(payload: SingleRequest):
    X = _make_dataframe_from_features(payload.features)

    # basic validation: no missing values
    if X.isnull().any(axis=None):
        missing = X.columns[X.isnull().any()].tolist()
        raise HTTPException(status_code=400, detail=f"Missing features: {missing}")

    try:
        preds = model.predict(X)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model prediction failed: {e}")

    return {"prediction": preds.tolist()[0]}

@app.post("/predict_batch", summary="Predict multiple wines at once", tags=["Prediction"])
def predict_batch(payload: BatchRequest):
    X = pd.DataFrame([f.dict() for f in payload.inputs])

    if feature_order:
        X = X.reindex(columns=feature_order)

    if X.isnull().any(axis=None):
        raise HTTPException(status_code=400, detail="Some rows have missing features")

    try:
        preds = model.predict(X)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model prediction failed: {e}")

    return {"predictions": preds.tolist()}
