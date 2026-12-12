"""
Email Phishing Prediction CLI for Phishield.

Loads the saved Scikit-learn Pipeline (`models/email_phishing_model_final.pkl`)
without retraining, analyzes an email message, and outputs:
1. Prediction (Phishing or Legitimate)
2. Confidence score (from the trained classifier's predicted probability)
3. Suspicious phrases found (from the separate rule-based indicator helper)
4. A basic safety recommendation
"""

import argparse
from pathlib import Path
from typing import Dict, Any, Optional

import joblib

from src.data_preprocessing import clean_email_text
from src.suspicious_indicators import (
    INDICATOR_DISCLAIMER,
    find_suspicious_indicators,
)


DEFAULT_MODEL_PATH = Path("models/email_phishing_model_final.pkl")


def load_model_artifact(model_path: Path = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """Load the saved Phishield model artifact from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "Run `python -m src.train_email_model` first."
        )
    return joblib.load(model_path)


def predict_email(
    raw_text: str,
    artifact: Optional[Dict[str, Any]] = None,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Dict[str, Any]:
    """
    Analyze a single email message and return prediction details.
    """
    if artifact is None:
        artifact = load_model_artifact(model_path)

    cleaned = clean_email_text(raw_text)
    if not cleaned:
        return {
            "status": "empty",
            "prediction": "Invalid / Empty Input",
            "confidence": None,
            "phishing_probability": None,
            "suspicious_indicators": [],
            "recommendation": (
                "No email text was provided. Please enter a non-empty email message to analyze."
            ),
        }

    pipeline = artifact["pipeline"]
    label_names = artifact.get("label_names", {0: "Legitimate", 1: "Phishing"})

    pred_num = int(pipeline.predict([cleaned])[0])
    pred_label = label_names.get(pred_num, str(pred_num))

    confidence: Optional[float] = None
    phishing_prob: Optional[float] = None
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([cleaned])[0]
        phishing_prob = float(probs[1])
        confidence = float(probs[pred_num])

    indicators = find_suspicious_indicators(raw_text)

    if pred_label == "Phishing":
        recommendation = (
            "Warning: This email matches patterns commonly seen in phishing emails. "
            "Do NOT click links, download attachments, or share passwords/payment details. "
            "Verify the sender through an official website or phone number."
        )
    elif indicators:
        recommendation = (
            "Caution: The ML model classified this email as Legitimate, but it contains "
            "common urgent/verification phrases. Double-check the sender address and "
            "confirm via an official channel before taking action."
        )
    else:
        recommendation = (
            "This email appears Legitimate based on the model's learned patterns. "
            "Still, always stay cautious with unexpected links, attachments, or requests."
        )

    return {
        "status": "ok",
        "model_name": artifact.get("selected_model_name", "Unknown"),
        "prediction": pred_label,
        "confidence": confidence,
        "phishing_probability": phishing_prob,
        "suspicious_indicators": indicators,
        "recommendation": recommendation,
    }


def format_prediction_result(result: Dict[str, Any]) -> str:
    """Format prediction output for clear terminal display."""
    lines = ["\n" + "=" * 60, "Phishield — Email Analysis Result", "=" * 60]

    if result["status"] == "empty":
        lines.append(f"Prediction:     {result['prediction']}")
        lines.append(f"Recommendation: {result['recommendation']}")
        lines.append("=" * 60)
        return "\n".join(lines)

    lines.append(f"Model Used:     {result.get('model_name')}")
    lines.append(f"Prediction:     {result['prediction']}")
    if result["confidence"] is not None:
        lines.append(
            f"Confidence:     {result['confidence'] * 100:.2f}% "
            "(model's estimated probability for this class; not a guarantee)"
        )
    else:
        lines.append("Confidence:     Not supported by this model")

    indicators = result["suspicious_indicators"]
    if indicators:
        lines.append(f"Suspicious Phrases Found ({len(indicators)}): {', '.join(indicators)}")
    else:
        lines.append("Suspicious Phrases Found: None")

    lines.append(INDICATOR_DISCLAIMER)
    lines.append(f"Recommendation: {result['recommendation']}")
    lines.append("=" * 60)
    return "\n".join(lines)


def interactive_cli(model_path: Path = DEFAULT_MODEL_PATH) -> None:
    """Run an interactive prompt so a user can paste and test email messages."""
    artifact = load_model_artifact(model_path)
    print(f"Loaded Phishield model: {artifact.get('selected_model_name')}")
    print("Paste your email text below. Type 'END' on a new line to analyze, or 'QUIT' to exit.\n")

    while True:
        print("Enter email text (finish with a line containing only END):")
        collected = []
        while True:
            try:
                line = input()
            except EOFError:
                return
            if line.strip().upper() == "QUIT" and not collected:
                print("Exiting Phishield.")
                return
            if line.strip().upper() == "END":
                break
            collected.append(line)

        email_text = "\n".join(collected)
        result = predict_email(email_text, artifact=artifact)
        print(format_prediction_result(result))
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phishield Email Phishing Prediction CLI")
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Email text to classify directly (if omitted, starts interactive mode).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the saved .pkl model artifact.",
    )
    args = parser.parse_args()

    if args.text is not None:
        result = predict_email(args.text, model_path=args.model)
        print(format_prediction_result(result))
    else:
        interactive_cli(model_path=args.model)


if __name__ == "__main__":
    main()
