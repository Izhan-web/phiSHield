"""Decode QR codes from image files and classify embedded web links."""

import argparse
import ipaddress
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, Optional, Union
from urllib.parse import urlsplit

import cv2
from sklearn.pipeline import Pipeline

from src.url_prediction import predict_url


@dataclass(frozen=True)
class QRScanResult:
    """Outcome of scanning an image for a QR-encoded web link."""

    message: str
    decoded_url: Optional[str] = None
    prediction: Optional[Dict[str, object]] = None


def _is_web_link(value: str) -> bool:
    """Accept HTTP(S) URLs and bare host-based web addresses."""
    if not value or any(character.isspace() for character in value):
        return False

    try:
        parsed = urlsplit(value)
        if parsed.scheme:
            if parsed.scheme.lower() not in ("http", "https"):
                return False
        else:
            candidate = value if value.startswith("//") else f"//{value}"
            parsed = urlsplit(candidate)
        hostname = parsed.hostname
    except ValueError:
        return False

    if not hostname:
        return False
    if parsed.scheme:
        return True
    if "@" in value:
        return False
    if hostname.lower() == "localhost" or "." in hostname:
        return True
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        return False
    return True


def scan_qr_image(
    image_path: Union[str, Path],
    pipeline: Optional[Pipeline] = None,
    allowlist_domains: Optional[FrozenSet[str]] = None,
) -> QRScanResult:
    """Decode one QR code from an image and classify it without opening its link."""
    path = Path(image_path)
    if not path.is_file():
        return QRScanResult(f"Could not read image file: {path}")

    try:
        image = cv2.imread(str(path))
    except cv2.error:
        return QRScanResult(f"Could not read image file: {path}")
    if image is None:
        return QRScanResult(f"Could not read image file: {path}")

    try:
        decoded_text, _, _ = cv2.QRCodeDetector().detectAndDecode(image)
    except cv2.error:
        return QRScanResult(f"Could not decode image file: {path}")
    if not decoded_text:
        return QRScanResult("No QR code found in the image.")

    decoded_url = decoded_text.strip()
    if not _is_web_link(decoded_url):
        return QRScanResult(
            "The QR code does not contain a valid HTTP or HTTPS web link."
        )

    return QRScanResult(
        "QR code scanned and URL classified.",
        decoded_url=decoded_url,
        prediction=(
            predict_url(decoded_url)
            if pipeline is None and allowlist_domains is None
            else predict_url(
                decoded_url,
                pipeline=pipeline,
                allowlist_domains=allowlist_domains,
            )
        ),
    )


def main() -> None:
    """Run QR scanning and URL prediction from the command line."""
    parser = argparse.ArgumentParser(
        description="Scan an image QR code and classify its web link; the link is not opened."
    )
    parser.add_argument("image", type=Path, help="Path to an image containing a QR code.")
    args = parser.parse_args()

    result = scan_qr_image(args.image)
    if result.prediction is None:
        print(result.message)
        return

    print(result.message)
    print(f"Decoded URL: {result.decoded_url}")
    print(f"Prediction: {result.prediction['prediction']}")
    if result.prediction["result_source"] == "allowlist":
        print("Result source: Tranco allowlist (not a model score)")
    else:
        print("Result source: URL model")
        probability = result.prediction["phishing_probability"]
        if not isinstance(probability, (float, int)):
            raise TypeError("URL predictor returned an invalid phishing probability.")
        print(f"Phishing probability: {probability:.4f}")


if __name__ == "__main__":
    main()
