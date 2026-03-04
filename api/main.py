# fastapi -> framework to run the backend
# uvicron -> server to run FastAPI locally
#   In terminal when it says Uvicorn running on http://127.0.0.1:8000 (go to this link/backend server)
#   You need to add a /docs to it (FastAPI automatic documentation)
#   The backend server runs FastAPI code, accepts requests, returns responses
# joblib -> load .pkl models
# numpy -> handle numeric arrays

# uvicorn api.main:app --reload

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

app = FastAPI(title = "Stellar Classification API")

# 1. Define the structure of the data that the user will send

# PredictRequest class defines exactly what the user must send
#   Which ML model do you want? List all stellar features
# PredictRequest inherits from BaseModel (special class from Pydantic)
#   BaseModel automatically does a lot of work for you (validation, parsing, default values, etc)

class PredictRequest(BaseModel):
    model: str                         # which model the user wants
    features: List[float]              # stellar features (u, g, i, etc)

# Load ML models, scaler, and label encoder
rf_model = joblib.load("Models/rf_model.pkl")
xgb_model = joblib.load("Models/xgb_model.pkl")
lgbm_model = joblib.load("Models/lgb_model.pkl")
scaler = joblib.load("Models/scaler.pkl")
label_encoder = joblib.load("Models/label_encoder.pkl")

# Creates new "door" in the backend, users send data here
# 2 main ways to send data to a server:
#   GET -> asks for info, like opening a webpage
#   POST -> sends data/json to server
# This tells FastAPI to call function predict

@app.post("/predict")

def predict(data: PredictRequest):

    try:

        # Error handling
        if len(data.features) != 8:
            return {"error": "You must provide exactly 8 raw features: alpha, delta, u, g, r, i, z, redshift."}
        
        for i, f in enumerate(data.features):
            if not isinstance(f, (int, float)):
                return {"error": f"Feature at position {i} is not numeric: {f}"}

        # Example inside your predict function
        raw_features = {
            "alpha": data.features[0],
            "delta": data.features[1],
            "u": data.features[2],
            "g": data.features[3],
            "r": data.features[4],
            "i": data.features[5],
            "z": data.features[6],
            "redshift": data.features[7]
        }

        # Compute derived features
        ug = raw_features["u"] - raw_features["g"]
        gr = raw_features["g"] - raw_features["r"]
        ri = raw_features["r"] - raw_features["i"]
        iz = raw_features["i"] - raw_features["z"]

        # Combine into final feature vector
        feature_names = ["alpha", "delta", "u", "g", "r", "i", "z", "redshift", "u-g", "g-r", "r-i", "i-z"]
        all_features = [
            raw_features["alpha"], raw_features["delta"], raw_features["u"], raw_features["g"],
            raw_features["r"], raw_features["i"], raw_features["z"], raw_features["redshift"],
            ug, gr, ri, iz
        ]

        # Convert features to 1-row DataFrame with proper column names
        X = pd.DataFrame([all_features], columns=feature_names)

        # Scale features to standard range
        X_scaled = scaler.transform(X)

        # Select model
        model_name = data.model.lower()
        if model_name == "rf":
            model = rf_model
        elif model_name == "xgb":
            model = xgb_model
        elif model_name == "lgbm":
            model = lgbm_model
        else:
            return {"error": "Invalid model. Choose 'rf', 'xgb', or 'lgbm'."}
        
        # Predict numeric label (0 for Star, 1 for Galaxy, 2 for Qso)
        pred_numeric = model.predict(X_scaled)

        # Convert numeric label back to class name (eg: [0] -> "Galaxy")
        class_mapping = {0: "GALAXY", 1: "QSO", 2: "STAR"}
        pred_class = class_mapping[int(pred_numeric[0])]

        # Prediction probability/confidence
        # model.predict_proba(X-scaled) -> [[0.02, 0.92, 0.06]]
        #   Meaning: Star (2%), Galaxy (92%), Qso (6%)
        # .max() -> 0.92 (grabs biggest value)

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_scaled).max()
        else:
            proba = None

        # Return response
        return {
            "model_used": model_name,
            "predicted_class": pred_class,
            "confidence": float(proba) if proba is not None else "N/A"
        }
    except Exception as e:
        return {"error": f"An error occurred during prediction: {str(e)}"}