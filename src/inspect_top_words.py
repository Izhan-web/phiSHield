"""Inspect averaged LinearSVC feature weights from the saved Phishield model."""

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "email_phishing_model_final.pkl"
TRAINING_DATA_PATH = PROJECT_ROOT / "data" / "email-dataset" / "cleaned_emails_v2.csv"
TOP_N = 30
MIN_SOURCE_DOCUMENTS = 5
MIN_SOURCE_RATE_RATIO = 3.0


def load_saved_pipeline(model_path: Path = MODEL_PATH) -> Pipeline:
    """Load and validate the saved model pipeline without fitting it."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved model not found: {model_path}")

    artifact: Dict[str, Any] = joblib.load(model_path)
    pipeline = artifact.get("pipeline")
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Model artifact does not contain a Scikit-learn Pipeline: {model_path}")
    return pipeline


def average_svm_weights(classifier: CalibratedClassifierCV) -> np.ndarray:
    """Average signed LinearSVC coefficients across calibrated folds."""
    if not np.array_equal(classifier.classes_, np.array([0, 1])):
        raise ValueError(
            "Expected model classes [0, 1], where 0 is Legitimate and 1 is Phishing."
        )
    if not classifier.calibrated_classifiers_:
        raise ValueError("The calibrated classifier contains no fitted fold estimators.")

    estimators = [calibrated.estimator for calibrated in classifier.calibrated_classifiers_]
    if not all(isinstance(estimator, LinearSVC) for estimator in estimators):
        raise TypeError("Expected each calibrated fold to contain a LinearSVC estimator.")

    coefficient_vectors = [estimator.coef_.ravel() for estimator in estimators]
    if len({vector.size for vector in coefficient_vectors}) != 1:
        raise ValueError("Calibrated fold estimators have incompatible coefficient sizes.")

    return np.mean(np.vstack(coefficient_vectors), axis=0)


def find_source_concentrated_terms(
    feature_indices: np.ndarray,
    training_matrix: csr_matrix,
    sources: np.ndarray,
) -> Tuple[Dict[int, Dict[str, int]], Dict[int, Tuple[str, float]]]:
    """Count feature-bearing training documents by source and flag concentration."""
    source_positions = {
        source: np.flatnonzero(sources == source)
        for source in sorted(set(sources.tolist()))
    }
    counts_by_feature: Dict[int, Dict[str, int]] = {
        int(index): {} for index in feature_indices
    }

    for source, positions in source_positions.items():
        source_counts = np.asarray(
            training_matrix[positions][:, feature_indices].getnnz(axis=0)
        ).ravel()
        for index, count in zip(feature_indices, source_counts):
            counts_by_feature[int(index)][source] = int(count)

    flagged: Dict[int, Tuple[str, float]] = {}
    for index, counts in counts_by_feature.items():
        total_documents = sum(counts.values())
        if total_documents < MIN_SOURCE_DOCUMENTS:
            continue

        source_rates = {
            source: counts[source] / len(positions)
            for source, positions in source_positions.items()
        }
        dominant_source, dominant_rate = max(source_rates.items(), key=lambda item: item[1])
        other_rates = [
            rate for source, rate in source_rates.items() if source != dominant_source
        ]
        next_rate = max(other_rates, default=0.0)
        rate_ratio = float("inf") if next_rate == 0.0 else dominant_rate / next_rate
        if rate_ratio >= MIN_SOURCE_RATE_RATIO:
            flagged[index] = (dominant_source, rate_ratio)

    return counts_by_feature, flagged


def print_rankings(
    title: str,
    indices: np.ndarray,
    weights: np.ndarray,
    feature_names: np.ndarray,
    flagged: Dict[int, Tuple[str, float]],
) -> None:
    """Print ranked features and mark terms concentrated in one data source."""
    print(f"\n{title}")
    for rank, index in enumerate(indices, start=1):
        index = int(index)
        marker = ""
        if index in flagged:
            source, rate_ratio = flagged[index]
            ratio_label = (
                "no occurrences elsewhere"
                if np.isinf(rate_ratio)
                else f"{rate_ratio:.1f}x rate"
            )
            marker = f"  [REVIEW: {source}, {ratio_label}]"
        print(f"{rank:2}. {feature_names[index]!r} ({weights[index]:+.6f}){marker}")


def print_source_counts(
    feature_indices: np.ndarray,
    feature_names: np.ndarray,
    counts_by_feature: Dict[int, Dict[str, int]],
    flagged: Dict[int, Tuple[str, float]],
) -> None:
    """Show document counts per source for every flagged term."""
    if not flagged:
        print("\nNo top-ranked terms met the source-concentration flag rule.")
        return

    source_names = sorted(next(iter(counts_by_feature.values())).keys())
    print("\nTraining-document counts for flagged terms")
    print("Counts are emails containing the feature, not repeated occurrences within an email.")
    print(" | ".join(["term", "dominant source (rate ratio)", *source_names, "total"]))
    for index in feature_indices:
        index = int(index)
        if index not in flagged:
            continue
        dominant_source, rate_ratio = flagged[index]
        ratio_label = (
            "no occurrences elsewhere"
            if np.isinf(rate_ratio)
            else f"{rate_ratio:.1f}x"
        )
        counts = counts_by_feature[index]
        row = [
            repr(feature_names[index]),
            f"{dominant_source} ({ratio_label})",
            *(str(counts[source]) for source in source_names),
            str(sum(counts.values())),
        ]
        print(" | ".join(row))


def main() -> None:
    """Print the strongest averaged terms and source concentration checks."""
    pipeline = load_saved_pipeline()
    vectorizer = pipeline.named_steps.get("tfidf")
    classifier = pipeline.named_steps.get("clf")
    if not isinstance(vectorizer, TfidfVectorizer):
        raise TypeError("Saved pipeline does not contain a TfidfVectorizer named 'tfidf'.")
    if not isinstance(classifier, CalibratedClassifierCV):
        raise TypeError("Saved pipeline does not contain a CalibratedClassifierCV named 'clf'.")

    training_data = pd.read_csv(
        TRAINING_DATA_PATH,
        usecols=["text", "split", "source"],
    )
    training_data = training_data.loc[training_data["split"] == "train"].reset_index(drop=True)
    if training_data.empty:
        raise ValueError(f"No training rows found in {TRAINING_DATA_PATH}")

    training_matrix = vectorizer.transform(training_data["text"].astype(str).to_numpy())
    sources = training_data["source"].astype(str).to_numpy()
    feature_names = vectorizer.get_feature_names_out()
    weights = average_svm_weights(classifier)
    if weights.size != feature_names.size:
        raise ValueError("Model coefficient count does not match the TF-IDF vocabulary.")

    phishing_indices = np.argsort(weights)[-TOP_N:][::-1]
    legitimate_indices = np.argsort(weights)[:TOP_N]
    top_indices = np.unique(np.concatenate([phishing_indices, legitimate_indices]))
    counts_by_feature, flagged = find_source_concentrated_terms(
        top_indices,
        training_matrix,
        sources,
    )

    print(f"Model: {MODEL_PATH}")
    print(f"Training emails checked: {len(training_data):,}")
    print(
        "Dataset-quirk review rule: at least "
        f"{MIN_SOURCE_DOCUMENTS} training emails contain the term, and its "
        f"per-email rate in one source is at least {MIN_SOURCE_RATE_RATIO:.0f}x "
        "the next-highest source rate."
    )
    print("Positive averaged SVM weights favor Phishing; negative weights favor Legitimate.")
    print_rankings(
        "Top terms favoring Phishing",
        phishing_indices,
        weights,
        feature_names,
        flagged,
    )
    print_rankings(
        "Top terms favoring Legitimate",
        legitimate_indices,
        weights,
        feature_names,
        flagged,
    )
    print_source_counts(top_indices, feature_names, counts_by_feature, flagged)


if __name__ == "__main__":
    main()
