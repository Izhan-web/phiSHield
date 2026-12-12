"""Compare URL models with grouped cross-validation on training rows only."""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.url_features import extract_url_feature_frame
from src.url_preprocessing import normalize_url


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "url-dataset" / "cleaned_urls.csv"
RANDOM_STATE = 42
N_SPLITS = 5
TOP_NGRAMS = 15
MIN_QUIRK_DOCUMENTS = 5
MIN_QUIRK_RATE_RATIO = 3.0
CHAR_TFIDF_PARAMS = {
    "analyzer": "char",
    "ngram_range": (3, 5),
    "lowercase": True,
    "dtype": np.float32,
}


def load_training_rows() -> pd.DataFrame:
    """Load only training rows from the cleaned URL dataset."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Cleaned URL dataset not found: {DATA_PATH}")

    training_chunks = []
    for chunk in pd.read_csv(
        DATA_PATH,
        usecols=["url", "label", "registered_domain", "source", "split"],
        chunksize=25_000,
    ):
        training_chunk = chunk.loc[chunk["split"] == "train"].drop(
            columns="split"
        )
        if not training_chunk.empty:
            training_chunks.append(training_chunk)

    if not training_chunks:
        raise ValueError(f"No training rows found in {DATA_PATH}")

    training = pd.concat(training_chunks, ignore_index=True)
    if training[["url", "label", "registered_domain", "source"]].isna().any().any():
        raise ValueError("Training rows contain missing URL or grouping metadata.")
    if not training["label"].isin([0, 1]).all():
        raise ValueError("URL labels must be 0 (Legitimate) or 1 (Phishing).")
    return training


def make_grouped_folds(
    labels: np.ndarray,
    groups: np.ndarray,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create and verify the shared StratifiedGroupKFold splits."""
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    folds = list(splitter.split(np.zeros(len(labels)), labels, groups))
    for fold_number, (train_indices, validation_indices) in enumerate(folds, start=1):
        train_domains = set(groups[train_indices])
        validation_domains = set(groups[validation_indices])
        if train_domains.intersection(validation_domains):
            raise RuntimeError(f"Registered-domain overlap found in fold {fold_number}.")
    return folds


def fold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate accuracy, phishing precision, recall, and F1 for one fold."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def add_fold_result(
    results: Dict[str, List[Dict[str, float]]],
    oof_predictions: Dict[str, np.ndarray],
    model_name: str,
    fold_number: int,
    validation_indices: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
) -> None:
    """Store fold metrics and out-of-fold predictions for one model."""
    results[model_name].append(fold_metrics(labels[validation_indices], predictions))
    if (oof_predictions[model_name][validation_indices] != -1).any():
        raise RuntimeError(
            f"Validation rows were assigned twice for {model_name}, fold {fold_number}."
        )
    oof_predictions[model_name][validation_indices] = predictions


def make_random_forest() -> RandomForestClassifier:
    """Return the existing fixed Random Forest settings."""
    return RandomForestClassifier(
        n_estimators=100,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def print_mean_metrics(
    model_names: List[str],
    results: Dict[str, List[Dict[str, float]]],
) -> None:
    """Print the mean of each requested metric across the five folds."""
    print("\nMean fold metrics")
    print(f"{'Model':<40} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    for model_name in model_names:
        means = {
            metric: float(np.mean([fold[metric] for fold in results[model_name]]))
            for metric in ("accuracy", "precision", "recall", "f1")
        }
        print(
            f"{model_name:<40} "
            f"{means['accuracy']:>10.4f} "
            f"{means['precision']:>10.4f} "
            f"{means['recall']:>10.4f} "
            f"{means['f1']:>10.4f}"
        )


def print_source_false_positive_rates(
    model_names: List[str],
    sources: np.ndarray,
    labels: np.ndarray,
    oof_predictions: Dict[str, np.ndarray],
) -> None:
    """Report pooled out-of-fold FPRs for legitimate URLs per source."""
    print("\nOut-of-fold false-positive rates on safe links by source")
    for model_name in model_names:
        print(f"  {model_name}")
        for source in ("PhiUSIIL", "faizann24"):
            safe_mask = (sources == source) & (labels == 0)
            tn, fp, _, _ = confusion_matrix(
                labels[safe_mask],
                oof_predictions[model_name][safe_mask],
                labels=[0, 1],
            ).ravel()
            fpr = fp / (fp + tn) if fp + tn else float("nan")
            print(f"    {source}: {fpr:.4f} ({fp:,}/{fp + tn:,})")


def source_counts_for_ngrams(
    ngrams: List[str],
    normalized_urls: List[str],
    sources: np.ndarray,
) -> Dict[str, Dict[str, int]]:
    """Count training emails containing each n-gram, grouped by source."""
    counts = {
        ngram: {
            source: 0
            for source in sorted(set(sources.tolist()))
        }
        for ngram in ngrams
    }
    for url, source in zip(normalized_urls, sources):
        for ngram in ngrams:
            if ngram in url:
                counts[ngram][source] += 1
    return counts


def flag_source_quirks(
    counts: Dict[str, Dict[str, int]],
    source_sizes: Dict[str, int],
) -> Dict[str, Tuple[str, float]]:
    """Flag terms whose training-document rate is concentrated in one source."""
    flagged = {}
    for ngram, source_counts in counts.items():
        if sum(source_counts.values()) < MIN_QUIRK_DOCUMENTS:
            continue
        rates = {
            source: count / source_sizes[source]
            for source, count in source_counts.items()
        }
        dominant_source, dominant_rate = max(rates.items(), key=lambda item: item[1])
        next_rate = max(
            (rate for source, rate in rates.items() if source != dominant_source),
            default=0.0,
        )
        ratio = float("inf") if next_rate == 0.0 else dominant_rate / next_rate
        if ratio >= MIN_QUIRK_RATE_RATIO:
            flagged[ngram] = (dominant_source, ratio)
    return flagged


def print_ngram_importance(
    coefficient_sums: Dict[str, float],
    normalized_urls: List[str],
    sources: np.ndarray,
) -> None:
    """Print strongest averaged character n-grams and source-concentration counts."""
    mean_coefficients = {
        ngram: coefficient_sum / N_SPLITS
        for ngram, coefficient_sum in coefficient_sums.items()
    }
    phishing_ngrams = sorted(
        mean_coefficients,
        key=mean_coefficients.get,
        reverse=True,
    )[:TOP_NGRAMS]
    legitimate_ngrams = sorted(
        mean_coefficients,
        key=mean_coefficients.get,
    )[:TOP_NGRAMS]
    selected_ngrams = list(dict.fromkeys(phishing_ngrams + legitimate_ngrams))
    counts = source_counts_for_ngrams(selected_ngrams, normalized_urls, sources)
    source_sizes = {
        source: int(np.count_nonzero(sources == source))
        for source in sorted(set(sources.tolist()))
    }
    flagged = flag_source_quirks(counts, source_sizes)

    print("\nStrongest character n-grams (mean Logistic Regression coefficient)")
    for heading, ngrams in (
        ("Favoring phishing", phishing_ngrams),
        ("Favoring legitimate", legitimate_ngrams),
    ):
        print(f"  {heading}:")
        for ngram in ngrams:
            weight = mean_coefficients[ngram]
            marker = ""
            if ngram in flagged:
                source, ratio = flagged[ngram]
                ratio_text = "absent elsewhere" if np.isinf(ratio) else f"{ratio:.1f}x rate"
                marker = f" [REVIEW: {source}, {ratio_text}]"
            print(f"    {ngram!r}: {weight:+.5f}{marker}")

    print(
        "\nSource counts for flagged n-grams (training URLs containing the exact "
        "character sequence)"
    )
    if not flagged:
        print("  No top-ranked n-grams met the source-concentration rule.")
        return
    print("  N-gram | dominant source (rate ratio) | " + " | ".join(source_sizes))
    for ngram, (source, ratio) in flagged.items():
        ratio_text = "absent elsewhere" if np.isinf(ratio) else f"{ratio:.1f}x"
        source_counts = " | ".join(str(counts[ngram][item]) for item in source_sizes)
        print(f"  {ngram!r} | {source} ({ratio_text}) | {source_counts}")


def main() -> None:
    """Compare the three URL models on shared training-only grouped folds."""
    training = load_training_rows()
    normalized_urls = [normalize_url(url) for url in training["url"].astype(str)]
    lowercased_urls = [url.lower() for url in normalized_urls]
    labels = training["label"].astype(int).to_numpy()
    groups = training["registered_domain"].astype(str).to_numpy()
    sources = training["source"].astype(str).to_numpy()
    folds = make_grouped_folds(labels, groups)

    numeric_features = extract_url_feature_frame(normalized_urls)
    if numeric_features.empty or numeric_features.isna().any().any():
        raise ValueError("URL feature extraction returned an empty or incomplete feature table.")
    if "uppercase_count" not in numeric_features:
        raise ValueError("The URL feature table has no uppercase_count feature to ablate.")

    forest_features = {
        "Random Forest (all current features)": numeric_features,
        "Random Forest (without uppercase_count)": numeric_features.drop(
            columns=["uppercase_count"]
        ),
    }
    model_names = [
        "Random Forest (all current features)",
        "Random Forest (without uppercase_count)",
        "Logistic Regression (char 3-5 TF-IDF)",
    ]
    results = {name: [] for name in model_names}
    oof_predictions = {
        name: np.full(len(training), -1, dtype=int)
        for name in model_names
    }
    coefficient_sums: Dict[str, float] = defaultdict(float)

    print(f"Training URLs only: {len(training):,}")
    print(
        f"Cross-validation: {N_SPLITS}-fold StratifiedGroupKFold "
        "by registered_domain; phishing is the positive class."
    )
    print(
        "The source and domain columns are used only for grouping/reporting, "
        "never as model features."
    )

    for fold_number, (train_indices, validation_indices) in enumerate(folds, start=1):
        for model_name in model_names[:2]:
            features = forest_features[model_name]
            model = make_random_forest()
            model.fit(features.iloc[train_indices], labels[train_indices])
            predictions = model.predict(features.iloc[validation_indices])
            add_fold_result(
                results,
                oof_predictions,
                model_name,
                fold_number,
                validation_indices,
                labels,
                predictions,
            )

        text_model = Pipeline(
            [
                ("tfidf", TfidfVectorizer(**CHAR_TFIDF_PARAMS)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        text_model.fit(
            [lowercased_urls[index] for index in train_indices],
            labels[train_indices],
        )
        text_predictions = text_model.predict(
            [lowercased_urls[index] for index in validation_indices]
        )
        text_model_name = model_names[2]
        add_fold_result(
            results,
            oof_predictions,
            text_model_name,
            fold_number,
            validation_indices,
            labels,
            text_predictions,
        )
        classifier = text_model.named_steps["classifier"]
        for ngram, coefficient in zip(
            text_model.named_steps["tfidf"].get_feature_names_out(),
            classifier.coef_.ravel(),
        ):
            coefficient_sums[ngram] += float(coefficient)

    for model_name in model_names:
        if (oof_predictions[model_name] < 0).any():
            raise RuntimeError(f"Some rows lack out-of-fold predictions for {model_name}.")

    print_mean_metrics(model_names, results)
    print_source_false_positive_rates(model_names, sources, labels, oof_predictions)
    print_ngram_importance(coefficient_sums, lowercased_urls, sources)


if __name__ == "__main__":
    main()
