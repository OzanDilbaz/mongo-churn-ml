# Telco Customer Churn — MongoDB & Machine Learning Pipeline

**Student:** Ozan Dilbaz (`240408022`)  
End-to-end two-way integration between **MongoDB 7.0**, **scikit-learn**, and **FastAPI** for customer churn prediction. Customer profiles are stored as nested BSON documents (`demographics`, `services`, `billing`), queried directly from MongoDB for training, and predictions plus run metrics are written back into dedicated collections (`predictions`, `model_runs`).

## Project Deliverables
- **GitHub Repository:** [https://github.com/OzanDilbaz/mongo-churn-ml]
- **Project Report (PDF):** [Ozan_Dilbaz_240408022_Project_Report.pdf](./Ozan_Dilbaz_240408022_Project_Report.pdf)
- **Architecture Diagrams:** [PNG Diagram](./mermaid-diagram-2026-12-21-113457.png) | [SVG Diagram](./mermaid-diagram-2026-12-21-113459.svg) | [Mermaid Source](./diagrams/architecture.mmd)
- **Medium Article:** (https://medium.com/@odilbaz1427/building-a-two-way-machine-learning-pipeline-with-mongodb-python-and-fastapi-91ae9ed93c97)


## System Architecture

![System Architecture](./mermaid-diagram-2026-12-21-113457.png)

## Model Evaluation & Pipeline Timing

Dataset: Kaggle Telco Customer Churn (`7,043` documents fetched from MongoDB; `11` blank `totalCharges` values imputed with `0.0`). Models were trained on an 80/20 stratified split (`1,409` test records) with `class_weight="balanced"`.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 73.81% | 50.43% | 78.34% | 61.36% | 0.8416 | 32.80 ms |
| **Random Forest (Selected)** | **75.80%** | **53.03%** | **77.27%** | **62.89%** | **0.8414** | **543.34 ms** |

- **MongoDB Fetch (`find`):** `30.76 ms`
- **BSON-to-DataFrame Flattening (`pd.json_normalize`):** `43.54 ms`
- **Prediction Write-back (`insert_many` + index build):** `55.27 ms`

## Quick Setup

```powershell
docker compose up -d
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/seed_db.py
python ml/train_and_predict.py
uvicorn app.main:app --reload
```

Dashboard URL: `http://localhost:8000`
