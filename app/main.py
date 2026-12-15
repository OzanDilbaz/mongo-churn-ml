from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pymongo import MongoClient, DESCENDING

MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "telco_churn_db"
MODEL_PATH = Path("ml/churn_model.joblib")
STATIC_DIR = Path("app/static")

app = FastAPI(title="Telco Churn Prediction & MongoDB Integration")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

client = MongoClient(MONGO_URI)
db = client[DB_NAME]


class CustomerInput(BaseModel):
    customerID: str
    gender: str = "Female"
    seniorCitizen: int = 0
    partner: str = "No"
    dependents: str = "No"
    phoneService: str = "Yes"
    multipleLines: str = "No"
    internetService: str = "Fiber optic"
    onlineSecurity: str = "No"
    onlineBackup: str = "No"
    deviceProtection: str = "No"
    techSupport: str = "No"
    streamingTV: str = "Yes"
    streamingMovies: str = "Yes"
    tenure: int = 2
    contract: str = "Month-to-month"
    paperlessBilling: str = "Yes"
    paymentMethod: str = "Electronic check"
    monthlyCharges: float = 89.5
    totalCharges: float = 179.0


def risk_bucket(prob: float) -> str:
    if prob >= 0.70:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


@app.get("/")
def serve_home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/metrics")
def get_latest_metrics():
    run = db["model_runs"].find_one({}, {"_id": 0}, sort=[("createdAt", DESCENDING)])
    if not run:
        raise HTTPException(status_code=404, detail="No training runs found yet.")
    return run


@app.get("/api/predictions")
def get_predictions(risk: Optional[str] = None, limit: int = 40):
    query = {}
    if risk in {"High", "Medium", "Low"}:
        query["riskLevel"] = risk

    cursor = (
        db["predictions"]
        .find(query, {"_id": 0})
        .sort("churnProbability", DESCENDING)
        .limit(min(limit, 200))
    )
    return {"items": list(cursor)}


@app.post("/api/predict")
def predict_single(payload: CustomerInput):
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=400, detail="Model not trained yet.")

    model = joblib.load(MODEL_PATH)

    nested_doc = {
        "demographics": {
            "gender": payload.gender,
            "seniorCitizen": payload.seniorCitizen,
            "partner": payload.partner,
            "dependents": payload.dependents,
        },
        "services": {
            "phoneService": payload.phoneService,
            "multipleLines": payload.multipleLines,
            "internetService": payload.internetService,
            "onlineSecurity": payload.onlineSecurity,
            "onlineBackup": payload.onlineBackup,
            "deviceProtection": payload.deviceProtection,
            "techSupport": payload.techSupport,
            "streamingTV": payload.streamingTV,
            "streamingMovies": payload.streamingMovies,
        },
        "billing": {
            "tenure": payload.tenure,
            "contract": payload.contract,
            "paperlessBilling": payload.paperlessBilling,
            "paymentMethod": payload.paymentMethod,
            "monthlyCharges": payload.monthlyCharges,
            "totalCharges": payload.totalCharges,
        },
    }

    df = pd.json_normalize([nested_doc], sep="_")
    prob = round(float(model.predict_proba(df)[0, 1]), 4)
    pred = "Yes" if prob >= 0.5 else "No"

    record = {
        "runId": "live_inference",
        "source": "live_api",
        "customerID": payload.customerID,
        "modelName": "SavedBestModel",
        "actualChurn": "Unknown",
        "predictedChurn": pred,
        "churnProbability": prob,
        "riskLevel": risk_bucket(prob),
        "summary": {
            "tenure": payload.tenure,
            "monthlyCharges": payload.monthlyCharges,
            "contract": payload.contract,
        },
        "predictedAt": datetime.now(timezone.utc),
    }
    db["predictions"].insert_one(record.copy())
    return record