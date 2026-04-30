"""
src/evaluate.py
---------------
Model evaluation for the Kaggle credit card fraud dataset.
Uses 'Class' as target column (not 'is_fraud').

Charts saved to data/:
  - confusion_matrix.png
  - roc_curve.png
  - pr_curve.png
  - threshold_analysis.png
"""

import os
import numpy as np
import pandas as pd
import joblib
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score,
    f1_score, precision_score, recall_score, accuracy_score,
)

with open("config/config.yaml", "r") as f:
    config = yaml.safe_load(f)

THRESHOLD = config["evaluation"]["threshold"]


def print_metrics(y_test, y_pred, y_proba, model_name="Model"):
    print(f"\n{'='*55}")
    print(f"  EVALUATION REPORT — {model_name}")
    print(f"{'='*55}")
    print(f"  Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"  Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"  F1-Score  : {f1_score(y_test, y_pred):.4f}")
    print(f"  ROC-AUC   : {roc_auc_score(y_test, y_proba):.4f}")
    print(f"  PR-AUC    : {average_precision_score(y_test, y_proba):.4f}  <- primary metric")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Legit', 'Fraud'])}")

    return {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall":    recall_score(y_test, y_pred),
        "f1":        f1_score(y_test, y_pred),
        "roc_auc":   roc_auc_score(y_test, y_proba),
        "pr_auc":    average_precision_score(y_test, y_proba),
    }


def plot_confusion_matrix(y_test, y_pred, save_path="data/confusion_matrix.png"):
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
                xticklabels=["Predicted Legit", "Predicted Fraud"],
                yticklabels=["Actual Legit", "Actual Fraud"],
                ax=ax, linewidths=1, linecolor="white")
    ax.set_title("Confusion Matrix — Fraud Detection", fontsize=13, fontweight="bold")

    textstr = f"TN={tn:,}  FP={fp:,}\nFN={fn:,}  TP={tp:,}"
    ax.text(2.3, 0.5, textstr, fontsize=10,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            transform=ax.transAxes, va="center")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[plot] Confusion matrix saved → {save_path}")


def plot_roc_curve(y_test, y_proba, save_path="data/roc_curve.png"):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc_val      = roc_auc_score(y_test, y_proba)

    plt.figure(figsize=(8, 5))
    plt.plot(fpr, tpr, color="#e74c3c", lw=2, label=f"ROC Curve (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    plt.fill_between(fpr, tpr, alpha=0.1, color="#e74c3c")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curve — Fraud Detection")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[plot] ROC curve saved → {save_path}")


def plot_precision_recall_curve(y_test, y_proba, save_path="data/pr_curve.png"):
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    plt.figure(figsize=(8, 5))
    plt.plot(recall, precision, color="#2980b9", lw=2, label=f"PR Curve (AP = {pr_auc:.4f})")
    plt.axhline(y=y_test.mean(), color="gray", linestyle="--", lw=1,
                label=f"Baseline ({y_test.mean():.4f})")
    plt.fill_between(recall, precision, alpha=0.1, color="#2980b9")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve\n(Primary metric for severe class imbalance)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[plot] PR curve saved → {save_path}")


def plot_threshold_analysis(y_test, y_proba, save_path="data/threshold_analysis.png"):
    thresholds = np.linspace(0.1, 0.9, 80)
    precisions, recalls, f1s = [], [], []

    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)
        precisions.append(precision_score(y_test, y_pred_t, zero_division=0))
        recalls.append(recall_score(y_test, y_pred_t, zero_division=0))
        f1s.append(f1_score(y_test, y_pred_t, zero_division=0))

    plt.figure(figsize=(10, 5))
    plt.plot(thresholds, precisions, label="Precision", color="#27ae60", lw=2)
    plt.plot(thresholds, recalls,    label="Recall",    color="#e74c3c",  lw=2)
    plt.plot(thresholds, f1s,        label="F1-Score",  color="#8e44ad",  lw=2, linestyle="--")
    plt.axvline(x=THRESHOLD, color="gray", linestyle=":", label=f"Default threshold ({THRESHOLD})")
    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")
    plt.title("Precision / Recall / F1 vs Decision Threshold")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[plot] Threshold analysis saved → {save_path}")


def run_evaluation(model, X_test, y_test, threshold=None):
    """Run all evaluation steps and save all charts."""
    threshold = threshold or THRESHOLD

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred  = (y_proba >= threshold).astype(int)

    metrics = print_metrics(y_test, y_pred, y_proba)

    os.makedirs("data", exist_ok=True)
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_proba)
    plot_precision_recall_curve(y_test, y_proba)
    plot_threshold_analysis(y_test, y_proba)

    return metrics
