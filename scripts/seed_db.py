import csv
from pathlib import Path
from pymongo import MongoClient, ASCENDING

MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "telco_churn_db"
CSV_PATH = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")


def transform_row(row: dict) -> dict:
    return {
        "customerID": row["customerID"],
        "demographics": {
            "gender": row["gender"],
            "seniorCitizen": int(row["SeniorCitizen"]),
            "partner": row["Partner"],
            "dependents": row["Dependents"],
        },
        "services": {
            "phoneService": row["PhoneService"],
            "multipleLines": row["MultipleLines"],
            "internetService": row["InternetService"],
            "onlineSecurity": row["OnlineSecurity"],
            "onlineBackup": row["OnlineBackup"],
            "deviceProtection": row["DeviceProtection"],
            "techSupport": row["TechSupport"],
            "streamingTV": row["StreamingTV"],
            "streamingMovies": row["StreamingMovies"],
        },
        "billing": {
            "tenure": int(row["tenure"]),
            "contract": row["Contract"],
            "paperlessBilling": row["PaperlessBilling"],
            "paymentMethod": row["PaymentMethod"],
            "monthlyCharges": float(row["MonthlyCharges"]),
            "totalCharges": row["TotalCharges"],
        },
        "churn": row["Churn"],
    }


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"CSV not found at {CSV_PATH}. Download it from Kaggle and place it in data/."
        )

    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    customers_col = db["customers"]

    customers_col.drop()

    documents = []
    with CSV_PATH.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            documents.append(transform_row(row))

    if documents:
        customers_col.insert_many(documents)

    customers_col.create_index([("customerID", ASCENDING)], unique=True)
    customers_col.create_index([("churn", ASCENDING)])
    customers_col.create_index([("billing.contract", ASCENDING)])

    print(f"Inserted {customers_col.count_documents({})} documents into '{DB_NAME}.customers'.")


if __name__ == "__main__":
    main()