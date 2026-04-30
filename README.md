# 💳 Credit Card Fraud Detection

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.34-FF4B4B.svg)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E.svg)](https://scikit-learn.org)
[![pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC.svg)](https://pytest.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end machine learning pipeline for detecting fraudulent credit card transactions in real time.

Trained on the **real** [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 actual transactions with a genuine 0.17% fraud rate. No synthetic data.

---

## 📌 Problem Statement

Credit card fraud is a severely imbalanced classification problem — legitimate transactions outnumber fraud by **~578:1** in this dataset. Standard accuracy metrics are useless here (a model that predicts "no fraud" every time gets 99.83% accuracy). The real challenge is:

- Catching as much fraud as possible (**recall**)
- Without blocking too many real customers (**precision**)
- Evaluated by **PR-AUC** — the only honest metric at this imbalance ratio

---

## 🏗️ Architecture

```
User
 │
 ▼
Streamlit UI (app/streamlit_app.py)
 │  HTTP POST /predict
 ▼
FastAPI Backend (api/main.py)
 │  Feature Engineering + Scaling
 ▼
Random Forest Model (models/fraud_detector.pkl)
 │
 ▼
Response: { is_fraud, fraud_probability, risk_level }
```

---

## 📁 Project Structure

```
credit-card-fraud-detection/
├── api/
│   └── main.py                  ← FastAPI backend (3 endpoints)
├── app/
│   └── streamlit_app.py         ← Streamlit dashboard
├── config/
│   └── config.yaml              ← All parameters, no hardcoded values
├── data/
│   ├── creditcard.csv           ← Download from Kaggle (see below)
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── pr_curve.png
│   ├── threshold_analysis.png
│   └── feature_importance.png
├── models/
│   ├── fraud_detector.pkl       ← Saved after training
│   └── scaler.pkl
├── notebooks/
│   └── EDA.ipynb                ← Exploratory data analysis
├── src/
│   ├── data_loader.py           ← Loads + validates Kaggle CSV
│   ├── feature_engineering.py   ← Derives Amount_log, Hour, is_night
│   ├── data_preprocessing.py    ← Scaling + SMOTE
│   ├── train_model.py           ← Trains + compares + saves best model
│   ├── evaluate.py              ← All evaluation metrics + charts
│   └── predict.py               ← Single + batch inference
├── tests/
│   ├── conftest.py
│   ├── test_feature_engineering.py
│   ├── test_preprocessing.py
│   └── test_predict.py
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

**Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

| Property | Value |
|---|---|
| Total transactions | 284,807 |
| Fraud cases | 492 (0.17%) |
| Legitimate cases | 284,315 (99.83%) |
| Features | V1–V28 (PCA), Amount, Time |
| Origin | European cardholders, September 2013 |

> `V1–V28` are PCA-transformed for privacy — they carry strong signal but are not humanly interpretable.

### Download the dataset

**Option A — Kaggle CLI:**
```bash
pip install kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip -d data/
```

**Option B — Manual:**
Go to [kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), download, and place `creditcard.csv` in the `data/` folder.

---

## 🤖 Machine Learning

### Feature Engineering

| Feature | Type | Description |
|---|---|---|
| `V1–V28` | Original | PCA-transformed (already scaled) |
| `Amount` | Original | Raw transaction amount |
| `Amount_log` | Engineered | `log(Amount + 1)` — reduces right skew |
| `Hour` | Engineered | Hour of day derived from `Time` column |
| `is_night` | Engineered | 1 if transaction between 11pm–5am |

### Model Results

| Model | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|
| Logistic Regression | ~0.74 | ~0.97 | ~0.73 |
| **Random Forest** ✅ | **~0.87** | **~0.98** | **~0.85** |

> **Why PR-AUC?** At 0.17% fraud rate, ROC-AUC is inflated and misleading. PR-AUC measures performance on the minority class directly — it's the correct metric here.

### Handling Class Imbalance

- **SMOTE** applied on training set only (never on test — that inflates metrics)
- `class_weight='balanced'` on both models
- Stratified train/test split to preserve 0.17% fraud ratio
- Model selected by **PR-AUC**, not accuracy or ROC-AUC

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/anjalithakkar13305-ui/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip -d data/
```

### 3. Train the Model

```bash
python src/train_model.py
```

Takes ~3–5 minutes. Saves model to `models/` and charts to `data/`.

### 4. Run Tests

```bash
pytest tests/ -v
```

### 5. Start the API

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

API docs: [http://localhost:8000/docs](http://localhost:8000/docs)

### 6. Launch the Dashboard

```bash
streamlit run app/streamlit_app.py
```

Dashboard: [http://localhost:8501](http://localhost:8501)

---

## 🔌 API Reference

### `GET /health`
Check if model is loaded and ready.
```json
{
  "status": "healthy",
  "model": "RandomForestClassifier",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### `POST /predict`
Predict fraud for a single transaction.

**Request:**
```json
{
  "V1": -1.36, "V2": -0.07, "V3": 2.53, "V4": 1.38,
  "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10,
  "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62,
  "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47,
  "V17": 0.21, "V18": 0.02, "V19": 0.40, "V20": 0.25,
  "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07,
  "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02,
  "Amount": 149.62,
  "threshold": 0.5
}
```

**Response:**
```json
{
  "is_fraud": 0,
  "fraud_probability": 0.0312,
  "risk_level": "LOW",
  "threshold_used": 0.5,
  "timestamp": "2024-01-15T10:30:00Z",
  "model_version": "1.0.0"
}
```

### `POST /predict/batch`
Send multiple transactions at once.
```json
{
  "total": 100,
  "flagged_fraud": 2,
  "results": [...]
}
```

---

## 📈 Evaluation Charts

Generated automatically to `data/` after running `train_model.py`:

- **Confusion Matrix** — True/False Positives and Negatives
- **ROC Curve** — AUC ~0.98
- **Precision-Recall Curve** — Primary evaluation chart for imbalanced data
- **Threshold Analysis** — How Precision, Recall, F1 shift as you move the decision boundary
- **Feature Importance** — Top Random Forest features (V-features dominate by design)

---

## ⚙️ Configuration

All parameters live in `config/config.yaml`. No hardcoded values anywhere in the codebase.

```yaml
evaluation:
  threshold: 0.5        # Adjust to trade recall vs precision
  primary_metric: pr_auc

random_forest:
  n_estimators: 200
  max_depth: 15
  class_weight: balanced

preprocessing:
  smote_sampling_strategy: 0.1
```

---

## 🔧 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| ML | scikit-learn, imbalanced-learn |
| Data | pandas, numpy |
| Visualization | matplotlib, seaborn, plotly |
| API | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit |
| Testing | pytest, pytest-cov |
| Config | PyYAML |
| Serialization | joblib |

---

## ⚠️ Honest Limitations

- `V1–V28` are PCA features — feature importance chart shows which components matter, but not what they mean in plain terms
- Dataset is from European cardholders in 2013 — model may not generalize across regions or time periods without retraining
- No authentication, rate limiting, or monitoring — this is a portfolio project, not a production deployment
- SMOTE generates synthetic minority samples — helps the model learn but does not replace collecting real fraud data

---

## 📄 License

MIT License — free to use, modify, and distribute.