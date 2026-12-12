"""Predict whether a URL is phishing using the saved Phishield URL model."""

import argparse
from pathlib import Path
from typing import Dict, Union

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from src.url_preprocessing import normalize_url


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "url_phishing_model.pkl"
CLASSIFICATION_THRESHOLD = 0.5


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load the saved URL classification pipeline."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"URL model not found at {model_path}. "
            "Run `python -m src.train_url_model` first."
        )
    pipeline = joblib.load(model_path)
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Saved URL model is not a Scikit-learn Pipeline: {model_path}")
    return pipeline


def predict_url(
    url: str,
    pipeline: Union[Pipeline, None] = None,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Dict[str, object]:
    """Normalize and lowercase a URL, then return its prediction and score."""
    normalized_url = normalize_url(url).lower()
    if pipeline is None:
        pipeline = load_model(model_path)

    probability = float(
        pipeline.predict_proba(np.asarray([normalized_url], dtype=object))[0, 1]
    )
    prediction = (
        "Phishing"
        if probability >= CLASSIFICATION_THRESHOLD
        else "Legitimate"
    )
    return {
        "url": url,
        "normalized_url": normalized_url,
        "prediction": prediction,
        "phishing_probability": probability,
    }


def main() -> None:
    """Run a one-URL command-line prediction."""
    parser = argparse.ArgumentParser(description="Classify a URL with Phishield.")
    parser.add_argument("--url", required=True, help="URL text to classify; it is not opened.")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the saved URL model pipeline.",
    )
    args = parser.parse_args()

    result = predict_url(args.url, model_path=args.model)
    print(f"Prediction: {result['prediction']}")
    print(f"Phishing probability: {result['phishing_probability']:.4f}")
    print(f"Normalized URL: {result['normalized_url']}")


if __name__ == "__main__":
    main()
