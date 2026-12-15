import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from pymongo import MongoClient, DESCENDING, ASCENDING
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "telco_churn_db"
MODEL_OUT = Path("ml/churn_model.joblib")


def risk_bucket(prob: float) -> str:
    if prob >= 0.70:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


def evaluate_model(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds).tolist()
    return {
        "accuracy": round(float(acc), 4),
        "errorRate": round(float(1.0 - acc), 4),
        "precision": round(float(precision_score(y_test, preds)), 4),
        "recall": round(float(recall_score(y_test, preds)), 4),
        "f1Score": round(float(f1_score(y_test, preds)), 4),
        "rocAuc": round(float(roc_auc_score(y_test, probs)), 4),
        "confusionMatrix": cm,
    }


def main():
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]

    t0 = time.perf_counter()
    raw_docs = list(db["customers"].find({}, {"_id": 0}))
    t1 = time.perf_counter()
    db_fetch_ms = round((t1 - t0) * 1000, 2)

    if not raw_docs:
        raise RuntimeError("No records found in MongoDB. Run scripts/seed_db.py first.")

    t2 = time.perf_counter()
    df = pd.json_normalize(raw_docs, sep="_")
    t3 = time.perf_counter()
    flatten_ms = round((t3 - t2) * 1000, 2)

    df["billing_totalCharges"] = pd.to_numeric(
        df["billing_totalCharges"], errors="coerce"
    )
    missing_charges = int(df["billing_totalCharges"].isna().sum())
    df["billing_totalCharges"] = df["billing_totalCharges"].fillna(0.0)

    y = (df["churn"] == "Yes").astype(int)
    customer_ids = df["customerID"]
    X = df.drop(columns=["customerID", "churn"])

    numeric_cols = [
        "demographics_seniorCitizen",
        "billing_tenure",
        "billing_monthlyCharges",
        "billing_totalCharges",
    ]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    X_train, X_test, y_train, y_test, _, id_test = train_test_split(
        X, y, customer_ids, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "LogisticRegression": Pipeline(
            steps=[
                ("prep", preprocessor),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("prep", preprocessor),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=10,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    results = {}
    trained_models = {}
    for name, pipe in candidates.items():
        ts = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_ms = round((time.perf_counter() - ts) * 1000, 2)
        metrics = evaluate_model(pipe, X_test, y_test)
        metrics["trainTimeMs"] = train_ms
        results[name] = metrics
        trained_models[name] = pipe

    best_name = max(results, key=lambda k: results[k]["f1Score"])
    best_model = trained_models[best_name]
    joblib.dump(best_model, MODEL_OUT)

    probs_test = best_model.predict_proba(X_test)[:, 1]
    preds_test = best_model.predict(X_test)
    run_timestamp = datetime.now(timezone.utc)
    run_id = run_timestamp.strftime("run_%Y%m%d_%H%M%S")

    prediction_docs = []
    for cid, actual, pred, prob, tenure, monthly, contract in zip(
        id_test,
        y_test,
        preds_test,
        probs_test,
        X_test["billing_tenure"],
        X_test["billing_monthlyCharges"],
        X_test["billing_contract"],
    ):
        prob_val = round(float(prob), 4)
        prediction_docs.append(
            {
                "runId": run_id,
                "customerID": cid,
                "modelName": best_name,
                "actualChurn": "Yes" if int(actual) == 1 else "No",
                "predictedChurn": "Yes" if int(pred) == 1 else "No",
                "churnProbability": prob_val,
                "riskLevel": risk_bucket(prob_val),
                "summary": {
                    "tenure": int(tenure),
                    "monthlyCharges": float(monthly),
                    "contract": contract,
                },
                "predictedAt": run_timestamp,
            }
        )

    t4 = time.perf_counter()
    pred_col = db["predictions"]
    pred_col.delete_many({"source": {"$ne": "live_api"}})
    pred_col.insert_many(prediction_docs)
    pred_col.create_index([("customerID", ASCENDING)])
    pred_col.create_index([("riskLevel", ASCENDING), ("churnProbability", DESCENDING)])
    write_ms = round((time.perf_counter() - t4) * 1000, 2)

    run_doc = {
        "runId": run_id,
        "selectedModel": best_name,
        "datasetSize": len(df),
        "testSize": len(X_test),
        "imputedTotalChargesCount": missing_charges,
        "timingsMs": {
            "dbFetchMs": db_fetch_ms,
            "bsonFlattenMs": flatten_ms,
            "predictionWriteMs": write_ms,
        },
        "models": results,
        "createdAt": run_timestamp,
    }
    db["model_runs"].insert_one(run_doc)

    print("\n=== PIPELINE SUMMARY ===")
    print(f"Total records fetched from MongoDB : {len(df)}")
    print(f"Imputed blank TotalCharges rows    : {missing_charges}")
    print(f"DB Fetch Time                      : {db_fetch_ms} ms")
    print(f"BSON Flattening Time               : {flatten_ms} ms")
    print(f"Prediction Write-back Time         : {write_ms} ms")
    print(f"Selected Model                     : {best_name}")
    for m_name, m_vals in results.items():
        print(f"\n--- {m_name} ---")
        for k, v in m_vals.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()