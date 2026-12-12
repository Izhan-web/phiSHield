"""
Model Evaluation Utilities for Phishield (Email Phishing Detection).

Provides functions to compute classification metrics (Accuracy, Precision,
Recall, F1-score, ROC-AUC, and Confusion Matrix), explain confusion matrix
outcomes in plain English, and save evaluation reports and plots.
"""

from pathlib import Path
from typing import Dict, Any, Optional

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so plots save cleanly without a GUI
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute standard binary classification metrics with Phishing (1) as positive class.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if y_prob is not None else None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": cm.tolist(),
    }
    return metrics


def save_confusion_matrix_plot(
    cm: np.ndarray,
    output_path: Path,
    model_name: str,
) -> None:
    """Save a clearly labeled confusion matrix heatmap as a PNG image."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    classes = ["Legitimate (0)", "Phishing (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=classes,
        yticklabels=classes,
        ylabel="Actual Label",
        xlabel="Predicted Label",
        title=f"Confusion Matrix — {model_name}\n(Untouched Test Set)",
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: Dict[str, Any],
    model_name: str,
    output_path: Path,
) -> str:
    """Save the detailed classification report and confusion matrix explanation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sk_report = classification_report(
        y_true,
        y_pred,
        target_names=["Legitimate (0)", "Phishing (1)"],
        digits=4,
    )

    roc_line = (
        f"ROC-AUC:   {metrics['roc_auc']:.4f}\n"
        if metrics.get("roc_auc") is not None
        else "ROC-AUC:   N/A\n"
    )

    content = (
        f"Phishield — Final Test Set Evaluation Report\n"
        f"Selected Model: {model_name}\n"
        f"{'=' * 60}\n\n"
        f"Summary Metrics (Phishing = Positive Class):\n"
        f"Accuracy:  {metrics['accuracy']:.4f}\n"
        f"Precision: {metrics['precision']:.4f}\n"
        f"Recall:    {metrics['recall']:.4f}\n"
        f"F1-Score:  {metrics['f1_score']:.4f}\n"
        f"{roc_line}\n"
        f"Detailed Classification Report:\n"
        f"{sk_report}\n"
        f"Confusion Matrix Breakdown:\n"
        f"- True Positives  (TP = {metrics['tp']:,}): Phishing emails correctly flagged as Phishing.\n"
        f"- True Negatives  (TN = {metrics['tn']:,}): Legitimate emails correctly allowed as Legitimate.\n"
        f"- False Positives (FP = {metrics['fp']:,}): Legitimate emails wrongly flagged as Phishing (false alarms).\n"
        f"- False Negatives (FN = {metrics['fn']:,}): Phishing emails missed and labeled Legitimate (highest security risk).\n"
    )

    output_path.write_text(content, encoding="utf-8")
    return content


def inspect_saved_model(model_path: Path = Path("models/email_phishing_model_final.pkl")) -> None:
    """Load the saved model artifact and print its stored metadata and test metrics."""
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found at {model_path}")
    artifact = joblib.load(model_path)
    print(f"Loaded model artifact from: {model_path}")
    print(f"Selected algorithm: {artifact.get('selected_model_name')}")
    print(f"Random seed: {artifact.get('random_state')}")
    print(f"Dataset info: {artifact.get('dataset_info')}")
    print(f"Test metrics: {artifact.get('test_metrics')}")


if __name__ == "__main__":
    inspect_saved_model()
