"""Predict whether a URL is phishing using a Tranco allowlist and saved model."""

import argparse
import csv
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, FrozenSet, Optional
from urllib.parse import urlsplit

import joblib
import numpy as np
import tldextract
from sklearn.pipeline import Pipeline

from src.url_preprocessing import normalize_url


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "url_phishing_model.pkl"
DEFAULT_ALLOWLIST_PATH = PROJECT_ROOT / "data" / "tranco_top10k.csv"
CLASSIFICATION_THRESHOLD = 0.5
SCHEME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
PUBLIC_HOSTING_SUFFIXES = (
    "appspot.com",
    "blogspot.com",
    "cloudfront.net",
    "ddns.net",
    "duckdns.org",
    "firebaseapp.com",
    "fly.dev",
    "github.io",
    "gitlab.io",
    "herokuapp.com",
    "netlify.app",
    "onrender.com",
    "pages.dev",
    "replit.app",
    "replit.dev",
    "shopify.com",
    "substack.com",
    "tumblr.com",
    "vercel.app",
    "web.app",
    "weebly.com",
    "wixsite.com",
    "wordpress.com",
    "workers.dev",
)
_TLD_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=(),
    cache_dir=None,
    fallback_to_snapshot=True,
    include_psl_private_domains=True,
)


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


def _normalize_allowlist_domain(domain: str) -> str:
    """Lowercase a listed hostname and ignore one leading www. prefix."""
    normalized = domain.strip().lower()
    if normalized.startswith("www."):
        normalized = normalized[4:]
    return normalized


def _is_public_hosting_domain(domain: str) -> bool:
    """Reject private-suffix tenants and known public page-hosting suffixes."""
    if any(
        domain == suffix or domain.endswith(f".{suffix}")
        for suffix in PUBLIC_HOSTING_SUFFIXES
    ):
        return True
    return _TLD_EXTRACTOR(domain).is_private


@lru_cache(maxsize=4)
def load_allowlist_domains(
    allowlist_path: Path = DEFAULT_ALLOWLIST_PATH,
) -> FrozenSet[str]:
    """Load exact Tranco hostnames, excluding public hosting platforms."""
    if not allowlist_path.is_file():
        raise FileNotFoundError(f"Tranco allowlist not found: {allowlist_path}")

    domains = set()
    with allowlist_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        for row_number, row in enumerate(reader, start=1):
            if len(row) != 2:
                raise ValueError(
                    f"Expected rank and domain columns at row {row_number} "
                    f"in {allowlist_path}."
                )
            rank, raw_domain = row
            if not rank.isdigit():
                raise ValueError(f"Invalid Tranco rank at row {row_number}: {rank!r}")
            domain = _normalize_allowlist_domain(raw_domain)
            if not domain:
                raise ValueError(f"Empty domain at row {row_number} in {allowlist_path}.")
            if not _is_public_hosting_domain(domain):
                domains.add(domain)

    if not domains:
        raise ValueError(f"No eligible domains found in {allowlist_path}")
    return frozenset(domains)


def is_allowlisted_url(url: str, domains: FrozenSet[str]) -> bool:
    """Match only a bare listed hostname, optionally with one www. prefix."""
    raw_url = url.strip()
    if not raw_url or "@" in raw_url:
        return False

    try:
        if raw_url.startswith("//") or SCHEME_PATTERN.match(raw_url):
            parsed = urlsplit(raw_url)
        else:
            parsed = urlsplit(f"//{raw_url}")
    except ValueError:
        return False

    if parsed.username is not None or parsed.password is not None:
        return False
    try:
        if parsed.port is not None:
            return False
    except ValueError:
        return False

    queryless_url = raw_url.split("#", maxsplit=1)[0]
    if parsed.path not in ("", "/") or parsed.query or "?" in queryless_url:
        return False

    hostname = parsed.hostname
    if not hostname:
        return False
    normalized_hostname = _normalize_allowlist_domain(hostname)
    return (
        normalized_hostname in domains
        and not _is_public_hosting_domain(normalized_hostname)
    )


def predict_url(
    url: str,
    pipeline: Optional[Pipeline] = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    allowlist_domains: Optional[FrozenSet[str]] = None,
    allowlist_path: Path = DEFAULT_ALLOWLIST_PATH,
) -> Dict[str, object]:
    """Return Known site for strict allowlist matches; otherwise use the model."""
    if allowlist_domains is None:
        allowlist_domains = load_allowlist_domains(allowlist_path)
    if is_allowlisted_url(url, allowlist_domains):
        return {
            "url": url,
            "prediction": "Known site",
            "result_source": "allowlist",
            "phishing_probability": None,
        }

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
        "result_source": "model",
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
    parser.add_argument(
        "--allowlist",
        type=Path,
        default=DEFAULT_ALLOWLIST_PATH,
        help="Path to the Tranco top-10,000 CSV.",
    )
    args = parser.parse_args()

    result = predict_url(
        args.url,
        model_path=args.model,
        allowlist_path=args.allowlist,
    )
    print(f"Prediction: {result['prediction']}")
    if result["result_source"] == "allowlist":
        print("Result source: Tranco allowlist (not a model score)")
    else:
        print("Result source: URL model")
        print(f"Phishing probability: {result['phishing_probability']:.4f}")
        print(f"Normalized URL: {result['normalized_url']}")


if __name__ == "__main__":
    main()
