# 💳 Credit Card Fraud Detection

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.34-FF4B4B.svg)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E.svg)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end machine learning pipeline for detecting fraudulent credit card transactions. Built as a portfolio project using the real-world [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), served via a **FastAPI** backend, and visualized through a **Streamlit** dashboard.

---

## 📌 Problem Statement

Credit card fraud detection is a highly imbalanced binary classification problem — legitimate transactions outnumber fraud by roughly 500:1 in this dataset. The goal is to:

- Maximize **recall** (catch as much fraud as possible)
- Keep **precision** high enough to avoid blocking real customers
- Operate in **near real-time** via an API

---

## 📁 Project Structure

```
fraud-detection/
├── data/
│   ├── creditcard.csv              ← Real Kaggle dataset (download separately)
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── pr_curve.png
│   ├── threshold_analysis.png
│   └── feature_importance.png
├── notebooks/
│   └── EDA.ipynb
├── src/
│   ├── data_loader.py              ← Loads + validates the Kaggle dataset
│   ├── feature_engineering.py
│   ├── data_preprocessing.py
│   ├── train_model.py
│   ├── evaluate.py
│   └── predict.py
├── api/
│   └── main.py
├── app/
│   └── streamlit_app.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_feature_engineering.py
│   └── test_predict.py
├── config/
│   └── config.yaml
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

This project uses the **real** [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):

- **284,807** real transactions from European cardholders (September 2013)
- **492 fraud cases** — just **0.17% fraud rate** (genuine imbalance)
- Features `V1–V28` are PCA-transformed for privacy. `Amount` and `Time` are raw.

### Download

```bash
pip install kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip -d data/
```

Or download manually from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` in `data/`.

---

## 🤖 Machine Learning

### Features
| Feature | Description |
|---|---|
| `V1–V28` | PCA-transformed transaction features (privacy-preserving) |
| `Amount` | Transaction amount |
| `Amount_log` | ⚙️ Engineered: log-transform to reduce skew |
| `Amount_scaled` | ⚙️ Engineered: standardized amount |
| `Hour` | ⚙️ Engineered: hour of day from `Time` |

### Models
| Model | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|
| Logistic Regression | ~0.74 | ~0.97 | ~0.73 |
| **Random Forest** ✅ | **~0.87** | **~0.98** | **~0.85** |

> Note: Metrics are on the real Kaggle dataset. PR-AUC is the primary metric — ROC-AUC is misleading for severe class imbalance.

### Handling Class Imbalance
- **SMOTE** on training set only
- `class_weight='balanced'` on both models
- PR-AUC as primary selection metric

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/fraud-detection.git
cd fraud-detection
pip install -r requirements.txt
```

### 2. Download the Dataset

```bash
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip -d data/
```

### 3. Train the Model

```bash
python src/train_model.py
```

### 4. Run Tests

```bash
pytest tests/ -v
```

### 5. Start the API

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 6. Launch the UI

```bash
streamlit run app/streamlit_app.py
```

---

## 🔌 API Reference

### `GET /health`
```json
{ "status": "healthy", "model": "RandomForestClassifier" }
```

### `POST /predict`
```json
{
  "V1": -1.36, "V2": -0.07, "V3": 2.53,
  "V4": 1.38, "V5": -0.34, "V6": 0.46,
  "V7": 0.24, "V8": 0.10, "V9": 0.36,
  "V10": 0.09, "V11": -0.55, "V12": -0.62,
  "V13": -0.99, "V14": -0.31, "V15": 1.47,
  "V16": -0.47, "V17": 0.21, "V18": 0.02,
  "V19": 0.40, "V20": 0.25, "V21": -0.02,
  "V22": 0.28, "V23": -0.11, "V24": 0.07,
  "V25": 0.13, "V26": -0.19, "V27": 0.13,
  "V28": -0.02, "Amount": 149.62,
  "threshold": 0.5
}
```

---

## ⚙️ Configuration

All parameters in `config/config.yaml`. No hardcoded values in source code.

---

## 🔧 Tech Stack

| Layer | Technology |
|---|---|
| ML | scikit-learn, imbalanced-learn |
| Data | pandas, numpy |
| Visualization | matplotlib, seaborn, plotly |
| API | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit |
| Testing | pytest |
| Config | PyYAML |

---

## ⚠️ Limitations

- `V1–V28` features are PCA-transformed — feature importance is not humanly interpretable
- Model is trained on European cardholders from 2013 — may not generalize to other regions/time periods
- This is a portfolio project, not a production system — no authentication, rate limiting, or monitoring

---

## 📄 License

MIT License
