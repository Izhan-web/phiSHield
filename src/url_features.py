"""Extract local, URL-text-only features for Phishield's URL detector."""

import ipaddress
import math
import re
from collections import Counter
from typing import Dict, Iterable
from urllib.parse import urlsplit

import pandas as pd
import tldextract

from src.url_preprocessing import normalize_url


_TLD_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=(),
    cache_dir=None,
    fallback_to_snapshot=True,
    include_psl_private_domains=True,
)


def _entropy(text: str) -> float:
    """Return Shannon character entropy for a string."""
    if not text:
        return 0.0
    counts = Counter(text.lower())
    length = len(text)
    return -sum(
        (count / length) * math.log2(count / length)
        for count in counts.values()
    )


def extract_url_features(url: str) -> Dict[str, float]:
    """Normalize a URL and extract numeric features without network access."""
    normalized = normalize_url(url)
    parsed = urlsplit(f"//{normalized}")
    hostname = (parsed.hostname or "").lower()
    path_segments = [segment for segment in parsed.path.split("/") if segment]
    query_parts = [part for part in parsed.query.split("&") if part]
    extracted = _TLD_EXTRACTOR(normalized)

    try:
        ipaddress.ip_address(hostname.rstrip("."))
        has_ip_address = 1.0
    except ValueError:
        has_ip_address = 0.0

    final_path_segment = path_segments[-1] if path_segments else ""
    has_file_extension = bool(re.search(r"\.[A-Za-z0-9]{1,10}$", final_path_segment))
    special_character_count = sum(not character.isalnum() for character in normalized)
    url_length = len(normalized)
    hostname_labels = hostname.split(".") if hostname else []
    subdomain_count = len(extracted.subdomain.split(".")) if extracted.subdomain else 0

    return {
        "url_length": float(url_length),
        "hostname_length": float(len(hostname)),
        "path_length": float(len(parsed.path)),
        "query_length": float(len(parsed.query)),
        "fragment_length": float(len(parsed.fragment)),
        "hostname_label_count": float(len(hostname_labels)),
        "subdomain_count": float(subdomain_count),
        "suffix_length": float(len(extracted.suffix)),
        "has_registered_domain": float(bool(extracted.top_domain_under_public_suffix)),
        "uses_private_suffix": float(extracted.is_private),
        "has_ip_address": has_ip_address,
        "path_depth": float(len(path_segments)),
        "query_parameter_count": float(len(query_parts)),
        "has_query": float(bool(parsed.query)),
        "has_fragment": float(bool(parsed.fragment)),
        "has_file_extension": float(has_file_extension),
        "has_double_slash_in_path": float("//" in parsed.path),
        "digit_count": float(sum(character.isdigit() for character in normalized)),
        "digit_ratio": (
            sum(character.isdigit() for character in normalized) / url_length
            if url_length
            else 0.0
        ),
        "letter_count": float(sum(character.isalpha() for character in normalized)),
        "uppercase_count": float(sum(character.isupper() for character in normalized)),
        "dot_count": float(normalized.count(".")),
        "hyphen_count": float(normalized.count("-")),
        "underscore_count": float(normalized.count("_")),
        "at_sign_count": float(normalized.count("@")),
        "percent_count": float(normalized.count("%")),
        "equals_count": float(normalized.count("=")),
        "ampersand_count": float(normalized.count("&")),
        "question_mark_count": float(normalized.count("?")),
        "special_character_ratio": (
            special_character_count / url_length if url_length else 0.0
        ),
        "hostname_entropy": _entropy(hostname),
    }


def extract_url_feature_frame(urls: Iterable[str]) -> pd.DataFrame:
    """Build a feature table from URLs, normalizing each URL before extraction."""
    return pd.DataFrame.from_records(extract_url_features(url) for url in urls)
