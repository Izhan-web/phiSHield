"""Compare URL classifiers with grouped CV on training rows only."""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.url_features import extract_url_feature_frame


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "url-dataset" / "cleaned_urls.csv"
RANDOM_STATE = 42
N_SPLITS = 5
TOP_FEATURES = 10


def build_models() -> Dict[str, Pipeline]:
    """Build fixed Logistic Regression and Random Forest baselines."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100,
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                )
            ]
        ),
    }


def load_training_rows() -> pd.DataFrame:
    """Load URL and split metadata, retaining only training rows for analysis."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Cleaned URL dataset not found: {DATA_PATH}")

    data = pd.read_csv(
        DATA_PATH,
        usecols=["url", "label", "registered_domain", "source", "split"],
    )
    training = data.loc[data["split"] == "train"].copy().reset_index(drop=True)
    if training.empty:
        raise ValueError(f"No training rows found in {DATA_PATH}")
    if training[["url", "label", "registered_domain", "source"]].isna().any().any():
        raise ValueError("Training rows contain missing URL or grouping metadata.")
    if not training["label"].isin([0, 1]).all():
        raise ValueError("URL labels must be 0 (Legitimate) or 1 (Phishing).")
    return training


def fold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate the requested metrics for one validation fold."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def print_source_false_positive_rates(
    sources: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
) -> None:
    """Print pooled out-of-fold false-positive rates for safe links by source."""
    print("\nOut-of-fold false-positive rates on safe links by source")
    for source in ("PhiUSIIL", "faizann24"):
        safe_mask = (sources == source) & (labels == 0)
        tn, fp, _, _ = confusion_matrix(
            labels[safe_mask],
            predictions[safe_mask],
            labels=[0, 1],
        ).ravel()
        rate = fp / (fp + tn) if fp + tn else float("nan")
        print(
            f"  {source}: FPR={rate:.4f} "
            f"({fp:,} false positives / {fp + tn:,} safe URLs)"
        )


def print_important_features(
    model_name: str,
    feature_names: List[str],
    fold_importances: List[np.ndarray],
) -> None:
    """Print mean feature importance across the fitted CV folds."""
    mean_importance = np.mean(np.vstack(fold_importances), axis=0)
    if model_name == "Logistic Regression":
        order = np.argsort(np.abs(mean_importance))[::-1][:TOP_FEATURES]
        print("\nMost important features (mean standardized Logistic Regression coefficients)")
        for index in order:
            print(f"  {feature_names[index]}: {mean_importance[index]:+.4f}")
    else:
        order = np.argsort(mean_importance)[::-1][:TOP_FEATURES]
        print("\nMost important features (mean Random Forest impurity importance)")
        for index in order:
            print(f"  {feature_names[index]}: {mean_importance[index]:.4f}")


def main() -> None:
    """Run grouped CV, report mean fold metrics, and summarize OOF predictions."""
    training = load_training_rows()
    urls = training["url"].astype(str).tolist()
    labels = training["label"].astype(int).to_numpy()
    groups = training["registered_domain"].astype(str).to_numpy()
    sources = training["source"].astype(str).to_numpy()

    features = extract_url_feature_frame(urls)
    feature_names = features.columns.tolist()
    if features.empty or features.isna().any().any():
        raise ValueError("URL feature extraction returned an empty or incomplete feature table.")

    cross_validation = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    model_names = list(build_models())
    scores: Dict[str, List[Dict[str, float]]] = {name: [] for name in model_names}
    out_of_fold_predictions = {
        name: np.full(len(training), -1, dtype=int) for name in model_names
    }
    fold_importances: Dict[str, List[np.ndarray]] = {name: [] for name in model_names}

    for fold_number, (train_indices, validation_indices) in enumerate(
        cross_validation.split(features, labels, groups),
        start=1,
    ):
        train_domains = set(groups[train_indices])
        validation_domains = set(groups[validation_indices])
        if train_domains.intersection(validation_domains):
            raise RuntimeError(f"Registered-domain overlap found in fold {fold_number}.")

        for model_name, model in build_models().items():
            model.fit(features.iloc[train_indices], labels[train_indices])
            predictions = model.predict(features.iloc[validation_indices])
            out_of_fold_predictions[model_name][validation_indices] = predictions
            scores[model_name].append(
                fold_metrics(labels[validation_indices], predictions)
            )

            classifier = model.named_steps["classifier"]
            if model_name == "Logistic Regression":
                fold_importances[model_name].append(classifier.coef_.ravel())
            else:
                fold_importances[model_name].append(classifier.feature_importances_)

    print(f"Training URLs only: {len(training):,}")
    print(
        f"Cross-validation: {N_SPLITS}-fold StratifiedGroupKFold "
        "by registered_domain; positive class: Phishing (1)"
    )
    print("Model features use normalized URL text only; source/domain are metadata.")
    print("\nMean fold metrics")
    print(f"{'Model':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")

    for model_name in model_names:
        mean_scores = {
            metric: float(np.mean([fold[metric] for fold in scores[model_name]]))
            for metric in ("accuracy", "precision", "recall", "f1")
        }
        print(
            f"{model_name:<22} "
            f"{mean_scores['accuracy']:>10.4f} "
            f"{mean_scores['precision']:>10.4f} "
            f"{mean_scores['recall']:>10.4f} "
            f"{mean_scores['f1']:>10.4f}"
        )
        predictions = out_of_fold_predictions[model_name]
        if (predictions < 0).any():
            raise RuntimeError(f"Some training rows lack OOF predictions for {model_name}.")
        print_source_false_positive_rates(sources, labels, predictions)
        print_important_features(
            model_name,
            feature_names,
            fold_importances[model_name],
        )


if __name__ == "__main__":
    main()
