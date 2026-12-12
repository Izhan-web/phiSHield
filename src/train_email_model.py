"""
Final Model Training and Evaluation for Phishield (Email Phishing Detection).

Trains the finalized TF-IDF + Calibrated Linear SVM Pipeline on the cleaned,
leak-free training split (`data/email-dataset/cleaned_emails_v2.csv`), evaluates
it across all untouched test sets (`orig_test`, `transactional_test`,
`nazario_test`, and `combined_test`), and saves the artifact to
`models/email_phishing_model_final.pkl`.
"""

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data_preprocessing import (
    DEFAULT_CLEANED_PATH,
    REALISTIC_BENCHMARK_PATH,
    prepare_combined_dataset,
)
from src.evaluate_email_model import (
    compute_metrics,
    save_classification_report,
    save_confusion_matrix_plot,
)

RANDOM_STATE = 42

MODEL_FINAL_OUTPUT_PATH = Path("models/email_phishing_model_final.pkl")
FINAL_EVAL_CSV_PATH = Path("reports/final_evaluation.csv")
REPORT_FINAL_TXT_PATH = Path("reports/classification_report_final.txt")
CONFUSION_FINAL_PNG_PATH = Path("reports/confusion_matrix_final.png")

TFIDF_PARAMS: Dict[str, Any] = {
    "lowercase": True,
    "ngram_range": (1, 2),       # Unigrams and bigrams
    "max_features": 30000,       # Vocabulary cap for fast laptop execution
    "min_df": 2,                 # Ignore words appearing in only 1 email
    "sublinear_tf": True,        # Log-scale term frequency
}


def build_calibrated_svm_pipeline(
    C: float = 1.0,
    class_weight: Optional[str] = None,
) -> Pipeline:
    """Create the TF-IDF + Calibrated Linear SVM Pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        (
            "clf",
            CalibratedClassifierCV(
                estimator=LinearSVC(
                    C=C,
                    class_weight=class_weight,
                    random_state=RANDOM_STATE,
                    max_iter=2000,
                ),
                cv=3,
                method="sigmoid",
            ),
        ),
    ])


def _evaluate_slice(pipeline: Pipeline, df_slice: pd.DataFrame, slice_name: str) -> Dict[str, Any]:
    """Evaluate a fitted pipeline on a dataset slice and return a flat metrics row."""
    X_s = df_slice["text"].astype(str).values
    y_s = df_slice["label_num"].astype(int).values
    y_prob = pipeline.predict_proba(X_s)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    has_both_classes = len(np.unique(y_s)) == 2
    m = compute_metrics(y_s, y_pred, y_prob if has_both_classes else None)
    neg_total = m["tn"] + m["fp"]
    fpr = (m["fp"] / neg_total) if neg_total > 0 else None

    return {
        "test_set": slice_name,
        "samples": int(len(y_s)),
        "accuracy": round(m["accuracy"], 4),
        "precision": round(m["precision"], 4) if has_both_classes else None,
        "recall": round(m["recall"], 4) if m["tp"] + m["fn"] > 0 else None,
        "f1_score": round(m["f1_score"], 4) if has_both_classes else None,
        "roc_auc": round(m["roc_auc"], 4) if m["roc_auc"] is not None else None,
        "fpr": round(fpr, 4) if fpr is not None else None,
        "tp": m["tp"],
        "tn": m["tn"],
        "fp": m["fp"],
        "fn": m["fn"],
    }


def train_final_model() -> Dict[str, Any]:
    """Train, evaluate, and save the finalized Phishield email detection model."""
    if not DEFAULT_CLEANED_PATH.exists():
        prepare_combined_dataset()

    df = pd.read_csv(DEFAULT_CLEANED_PATH).dropna(subset=["text", "label_num"]).reset_index(drop=True)
    df["label_num"] = df["label_num"].astype(int)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    orig_test_df = df[df["split"] == "orig_test"].reset_index(drop=True)
    tx_test_df = df[df["split"] == "transactional_test"].reset_index(drop=True)
    naz_test_df = df[df["split"] == "nazario_test"].reset_index(drop=True)
    combined_test_df = df[df["split"] != "train"].reset_index(drop=True)

    X_train = train_df["text"].astype(str).values
    y_train = train_df["label_num"].values

    print(f"Training samples: {len(train_df):,} (Phishing: {int(y_train.sum()):,}, Legitimate: {int((y_train == 0).sum()):,})")
    pipeline = build_calibrated_svm_pipeline(C=1.0, class_weight=None)
    pipeline.fit(X_train, y_train)

    slices = [
        ("orig_test (3,503)", orig_test_df),
        ("transactional_test", tx_test_df),
        ("nazario_test", naz_test_df),
        ("combined_test", combined_test_df),
    ]
    if REALISTIC_BENCHMARK_PATH.exists():
        bench_df = pd.read_csv(REALISTIC_BENCHMARK_PATH).dropna(subset=["text", "label_num"]).reset_index(drop=True)
        bench_df["label_num"] = bench_df["label_num"].astype(int)
        slices.append(("realistic_benchmark (200)", bench_df))
    eval_rows = [_evaluate_slice(pipeline, s_df, s_name) for s_name, s_df in slices]
    eval_df = pd.DataFrame(eval_rows)

    FINAL_EVAL_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(FINAL_EVAL_CSV_PATH, index=False)
    print("\n=== Final Model Evaluation ===")
    print(eval_df.to_string(index=False))

    X_comb = combined_test_df["text"].astype(str).values
    y_comb = combined_test_df["label_num"].values
    y_comb_prob = pipeline.predict_proba(X_comb)[:, 1]
    y_comb_pred = (y_comb_prob >= 0.5).astype(int)
    comb_metrics = compute_metrics(y_comb, y_comb_pred, y_comb_prob)

    save_classification_report(
        y_comb,
        y_comb_pred,
        comb_metrics,
        "Linear SVM (Calibrated) Final — Combined Test Set",
        REPORT_FINAL_TXT_PATH,
    )
    save_confusion_matrix_plot(
        np.array(comb_metrics["confusion_matrix"]),
        CONFUSION_FINAL_PNG_PATH,
        "Linear SVM (Calibrated) Final",
    )

    MODEL_FINAL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "selected_model_name": "Linear SVM (Calibrated) Final",
        "random_state": RANDOM_STATE,
        "label_names": {0: "Legitimate", 1: "Phishing"},
        "training_config": {
            "tfidf_params": TFIDF_PARAMS,
            "C": 1.0,
            "class_weight": None,
        },
        "dataset_info": {
            "cleaned_dataset_path": str(DEFAULT_CLEANED_PATH),
            "total_samples": int(len(df)),
            "train_samples": int(len(train_df)),
            "orig_test_samples": int(len(orig_test_df)),
            "transactional_test_samples": int(len(tx_test_df)),
            "nazario_test_samples": int(len(naz_test_df)),
            "combined_test_samples": int(len(combined_test_df)),
        },
        "test_metrics": comb_metrics,
        "slice_evaluation": eval_rows,
    }
    joblib.dump(artifact, MODEL_FINAL_OUTPUT_PATH)
    print(f"\nSaved finalized model to: {MODEL_FINAL_OUTPUT_PATH}")
    return artifact


if __name__ == "__main__":
    train_final_model()
