"""Train and evaluate the final URL phishing model."""

from pathlib import Path
import re
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.url_preprocessing import normalize_url


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "url-dataset" / "cleaned_urls.csv"
SAFE_LINKS_PATH = PROJECT_ROOT / "data" / "my_safe_links.txt"
MODEL_PATH = PROJECT_ROOT / "models" / "url_phishing_model.pkl"
RANDOM_STATE = 42
CLASSIFICATION_THRESHOLD = 0.5
CHUNK_SIZE = 25_000
TFIDF_PARAMS = {
    "analyzer": "char",
    "ngram_range": (3, 5),
    "lowercase": True,
    "dtype": np.float32,
}


def load_split_rows(split_name: str) -> pd.DataFrame:
    """Read the requested split from the cleaned URL dataset."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Cleaned URL dataset not found: {DATA_PATH}")

    selected_chunks = []
    for chunk in pd.read_csv(
        DATA_PATH,
        usecols=["url", "label", "source", "split"],
        chunksize=CHUNK_SIZE,
    ):
        selected = chunk.loc[chunk["split"] == split_name].drop(columns="split")
        if not selected.empty:
            selected_chunks.append(selected)

    if not selected_chunks:
        raise ValueError(f"No {split_name!r} rows found in {DATA_PATH}")

    rows = pd.concat(selected_chunks, ignore_index=True)
    if rows[["url", "label", "source"]].isna().any().any():
        raise ValueError(f"{split_name!r} rows contain missing URLs, labels, or sources.")
    if not rows["label"].isin([0, 1]).all():
        raise ValueError(f"{split_name!r} labels must be 0 (Legitimate) or 1 (Phishing).")
    return rows


def prepare_urls(urls: pd.Series) -> np.ndarray:
    """Apply the shared URL normalization and lowercase it for text modeling."""
    return np.asarray(
        [normalize_url(url).lower() for url in urls.astype(str)],
        dtype=object,
    )


def build_pipeline() -> Pipeline:
    """Create the step-4 character TF-IDF and Logistic Regression pipeline."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def load_safe_links() -> Tuple[list, list]:
    """Read numbered URLs from the user-provided safe-links text file."""
    if not SAFE_LINKS_PATH.is_file():
        raise FileNotFoundError(f"Safe-links file not found: {SAFE_LINKS_PATH}")

    urls = []
    for line_number, line in enumerate(
        SAFE_LINKS_PATH.read_text(encoding="utf-8-sig").splitlines(),
        start=1,
    ):
        value = line.strip()
        if not value:
            continue
        value = re.sub(r"^\d+\.\s*", "", value)
        if not value:
            raise ValueError(f"Safe-links file contains an empty entry at line {line_number}.")
        urls.append(value)
    if not urls:
        raise ValueError(f"No URLs found in {SAFE_LINKS_PATH}")
    return urls, [normalize_url(url).lower() for url in urls]


def evaluate_test_once(pipeline: Pipeline, test_rows: pd.DataFrame) -> None:
    """Score the held-out test split once and print all requested metrics."""
    test_urls = prepare_urls(test_rows["url"])
    y_true = test_rows["label"].astype(int).to_numpy()
    probabilities = pipeline.predict_proba(test_urls)[:, 1]
    predictions = (probabilities >= CLASSIFICATION_THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    if len(np.unique(y_true)) != 2:
        raise ValueError("The test split must contain both labels to calculate ROC-AUC.")

    print("\nHeld-out URL test results (one evaluation pass; threshold = 0.5)")
    print(f"Samples: {len(test_rows):,}")
    print(f"Accuracy:  {accuracy_score(y_true, predictions):.4f}")
    print(
        "Precision: "
        f"{precision_score(y_true, predictions, pos_label=1, zero_division=0):.4f}"
    )
    print(
        "Recall:    "
        f"{recall_score(y_true, predictions, pos_label=1, zero_division=0):.4f}"
    )
    print(f"F1:        {f1_score(y_true, predictions, pos_label=1, zero_division=0):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_true, probabilities):.4f}")
    print("Confusion matrix (rows=actual [Legitimate, Phishing], columns=predicted):")
    print(np.array([[tn, fp], [fn, tp]]))
    print("Safe-link false positive rate by source:")

    sources = test_rows["source"].astype(str).to_numpy()
    for source in sorted(set(sources)):
        safe_mask = (sources == source) & (y_true == 0)
        source_tn, source_fp, _, _ = confusion_matrix(
            y_true[safe_mask],
            predictions[safe_mask],
            labels=[0, 1],
        ).ravel()
        source_fpr = (
            source_fp / (source_tn + source_fp)
            if source_tn + source_fp
            else float("nan")
        )
        print(
            f"  {source}: {source_fpr:.4f} "
            f"({source_fp:,}/{source_tn + source_fp:,})"
        )


def score_safe_links(pipeline: Pipeline) -> None:
    """Print any safe-list URLs classified as phishing."""
    original_urls, normalized_urls = load_safe_links()
    probabilities = pipeline.predict_proba(np.asarray(normalized_urls, dtype=object))[:, 1]
    predictions = (probabilities >= CLASSIFICATION_THRESHOLD).astype(int)
    flagged = [
        (url, float(probability))
        for url, probability, prediction in zip(original_urls, probabilities, predictions)
        if prediction == 1
    ]

    print(f"\nSafe links scored: {len(original_urls)} (threshold = 0.5)")
    if not flagged:
        print("Flagged URLs: none")
        return
    print("Flagged URLs (classified as Phishing):")
    for url, probability in flagged:
        print(f"  {url} (phishing probability: {probability:.4f})")


def main() -> None:
    """Fit on all training rows, save the pipeline, and evaluate once."""
    training_rows = load_split_rows("train")
    training_urls = prepare_urls(training_rows["url"])
    training_labels = training_rows["label"].astype(int).to_numpy()

    pipeline = build_pipeline()
    pipeline.fit(training_urls, training_labels)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Training URLs: {len(training_rows):,}")
    print(f"Saved pipeline: {MODEL_PATH}")
    print(f"Model file size: {MODEL_PATH.stat().st_size:,} bytes")

    test_rows = load_split_rows("test")
    evaluate_test_once(pipeline, test_rows)
    score_safe_links(pipeline)


if __name__ == "__main__":
    main()
