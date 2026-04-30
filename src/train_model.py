"""
src/train_model.py
------------------
Trains Logistic Regression and Random Forest on the real Kaggle dataset.
Saves the best model by PR-AUC (not ROC-AUC — more honest for severe imbalance).
"""

import os
import sys
import yaml
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, f1_score,
    roc_auc_score, average_precision_score,
)

with open("config/config.yaml", "r") as f:
    config = yaml.safe_load(f)

MODEL_SAVE_PATH = config["model"]["save_path"]
RF_PARAMS       = config["random_forest"]
LR_PARAMS       = config["logistic_regression"]
RANDOM_STATE    = config["data"]["random_state"]


def build_logistic_regression():
    return LogisticRegression(
        C=LR_PARAMS["C"],
        max_iter=LR_PARAMS["max_iter"],
        class_weight=LR_PARAMS["class_weight"],
        random_state=LR_PARAMS["random_state"],
        solver="lbfgs",
    )


def build_random_forest():
    return RandomForestClassifier(
        n_estimators=RF_PARAMS["n_estimators"],
        max_depth=RF_PARAMS["max_depth"],
        min_samples_split=RF_PARAMS["min_samples_split"],
        min_samples_leaf=RF_PARAMS["min_samples_leaf"],
        class_weight=RF_PARAMS["class_weight"],
        random_state=RF_PARAMS["random_state"],
        n_jobs=RF_PARAMS["n_jobs"],
    )


def train_and_evaluate(model, model_name, X_train, X_test, y_train, y_test):
    print(f"\n{'='*55}")
    print(f"  Training: {model_name}")
    print(f"{'='*55}")

    model.fit(X_train, y_train)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    f1      = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc  = average_precision_score(y_test, y_proba)

    print(f"  F1-Score : {f1:.4f}")
    print(f"  ROC-AUC  : {roc_auc:.4f}")
    print(f"  PR-AUC   : {pr_auc:.4f}  ← primary metric")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Legit', 'Fraud'])}")

    return {
        "name":    model_name,
        "model":   model,
        "f1":      f1,
        "roc_auc": roc_auc,
        "pr_auc":  pr_auc,
        "y_pred":  y_pred,
        "y_proba": y_proba,
    }


def plot_feature_importance(model, feature_names, top_n=15):
    """Top feature importances — V-features will dominate. That's honest."""
    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1][:top_n]
    top_names   = [feature_names[i] for i in indices]
    top_vals    = importances[indices]

    plt.figure(figsize=(10, 6))
    plt.barh(range(top_n), top_vals[::-1], color="#e74c3c", alpha=0.8)
    plt.yticks(range(top_n), top_names[::-1])
    plt.xlabel("Feature Importance (Gini)")
    plt.title(f"Top {top_n} Feature Importances — Random Forest\n"
              "(V1-V28 are PCA features — not humanly interpretable)")
    plt.tight_layout()
    os.makedirs("data", exist_ok=True)
    plt.savefig("data/feature_importance.png", dpi=150)
    plt.close()
    print("[plot] Feature importance saved → data/feature_importance.png")


def compare_and_select(results: list) -> dict:
    """Select by PR-AUC — more meaningful than F1 or ROC-AUC at 0.17% fraud."""
    best = max(results, key=lambda r: r["pr_auc"])
    print(f"\n{'='*55}")
    print(f"  MODEL COMPARISON")
    print(f"{'='*55}")
    for r in results:
        marker = " ← BEST (by PR-AUC)" if r["name"] == best["name"] else ""
        print(f"  {r['name']:<28} PR-AUC={r['pr_auc']:.4f}  F1={r['f1']:.4f}{marker}")
    return best


def save_model(model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"[save] Model saved → {path}")


def run_training(X_train, X_test, y_train, y_test, feature_names):
    models = [
        ("Logistic Regression", build_logistic_regression()),
        ("Random Forest",       build_random_forest()),
    ]

    results = []
    for name, model in models:
        result = train_and_evaluate(model, name, X_train, X_test, y_train, y_test)
        results.append(result)

    rf_result = next(r for r in results if "Random Forest" in r["name"])
    plot_feature_importance(rf_result["model"], feature_names)

    best = compare_and_select(results)
    save_model(best["model"], MODEL_SAVE_PATH)
    return best


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    from data_loader import load_data
    from feature_engineering import engineer_features, get_numeric_features
    from data_preprocessing import preprocess_pipeline
    from evaluate import run_evaluation

    df = load_data()
    df = engineer_features(df)

    X_train, X_test, y_train, y_test, scaler = preprocess_pipeline(df)

    feature_names = list(X_train.columns) if hasattr(X_train, "columns") else get_numeric_features()

    best = run_training(X_train, X_test, y_train, y_test, feature_names)
    run_evaluation(best["model"], X_test, y_test)

    print(f"\n✅ Training complete. Best model: {best['name']}")
