"""Compare classifiers with cross-validation on the training split only."""

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.train_email_model import RANDOM_STATE, TFIDF_PARAMS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DATA_PATH = PROJECT_ROOT / "data" / "email-dataset" / "cleaned_emails_v2.csv"
N_SPLITS = 5


def build_models() -> Dict[str, ClassifierMixin]:
    """Create the three requested classifiers without tuning their settings."""
    return {
        "Linear SVM": LinearSVC(
            C=1.0,
            class_weight=None,
            random_state=RANDOM_STATE,
            max_iter=2000,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "Multinomial Naive Bayes": MultinomialNB(),
    }


def build_pipeline(classifier: ClassifierMixin) -> Pipeline:
    """Put TF-IDF inside each pipeline so it is fitted separately in every fold."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            ("classifier", classifier),
        ]
    )


def load_training_split() -> Tuple[pd.Series, pd.Series]:
    """Load only the existing training split; do not read held-out data."""
    if not TRAINING_DATA_PATH.is_file():
        raise FileNotFoundError(f"Training dataset not found: {TRAINING_DATA_PATH}")

    data = pd.read_csv(
        TRAINING_DATA_PATH,
        usecols=["text", "label_num", "split"],
    )
    training = data.loc[data["split"] == "train"].dropna(
        subset=["text", "label_num"]
    )
    if training.empty:
        raise ValueError(f"No training rows found in {TRAINING_DATA_PATH}")

    return (
        training["text"].astype(str).reset_index(drop=True),
        training["label_num"].astype(int).reset_index(drop=True),
    )


def main() -> None:
    """Run five-fold CV and print mean binary classification metrics."""
    texts, labels = load_training_split()
    cross_validation = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
        "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
        "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
    }

    print(f"Training emails: {len(texts):,}")
    print(f"Cross-validation: {N_SPLITS}-fold stratified; positive class: Phishing (1)")
    print("TF-IDF is fitted inside each fold. No test or benchmark rows are loaded.")
    print("\nMean cross-validation scores")
    print(f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")

    for model_name, classifier in build_models().items():
        pipeline = build_pipeline(classifier)
        scores = cross_validate(
            pipeline,
            texts,
            labels,
            cv=cross_validation,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        means = {
            metric: scores[f"test_{metric}"].mean()
            for metric in ("accuracy", "precision", "recall", "f1")
        }
        print(
            f"{model_name:<25} "
            f"{means['accuracy']:>10.4f} "
            f"{means['precision']:>10.4f} "
            f"{means['recall']:>10.4f} "
            f"{means['f1']:>10.4f}"
        )


if __name__ == "__main__":
    main()
