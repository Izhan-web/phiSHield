"""
Simple Suspicious Indicator Detector for Phishield.

This module provides a rule-based helper that scans email text for common
phishing-related words and phrases (such as "verify your account" or
"urgent action required").

IMPORTANT:
    This module is intentionally kept separate from the Machine Learning model.
    Finding a suspicious phrase does NOT independently prove that an email is
    phishing — legitimate emails (for example, password resets or bank alerts
    you actually requested) can also contain these phrases.
"""

import re
from typing import List


# Common phishing-related phrases grouped for readability.
# All matching is performed case-insensitively.
SUSPICIOUS_PHRASES: List[str] = [
    # Account & identity verification
    "verify your account",
    "confirm your identity",
    "confirm your account",
    "account suspended",
    "account has been suspended",
    "account locked",
    "account will be closed",
    "unauthorized login",
    "unusual activity",
    "security alert",
    # Urgency & pressure tactics
    "urgent action required",
    "immediate action required",
    "act now",
    "within 24 hours",
    "final warning",
    "failure to comply",
    # Financial & payment lures
    "update payment information",
    "update your billing",
    "payment declined",
    "wire transfer",
    "bank account details",
    # Rewards & prizes
    "claim your prize",
    "you have won",
    "congratulations you won",
    "free gift",
    # Generic credential / link prompts
    "click here to login",
    "reset your password",
    "validate your credentials",
]

INDICATOR_DISCLAIMER = (
    "Note: Suspicious phrases are only heuristic indicators. Finding one does NOT "
    "independently prove that a message is phishing, and legitimate emails may "
    "occasionally use similar wording."
)


def find_suspicious_indicators(text: str) -> List[str]:
    """
    Scan an email message for known suspicious words and phrases.

    Args:
        text: Raw email text to inspect.

    Returns:
        A sorted list of unique suspicious phrases found in the message.
    """
    if not text or not isinstance(text, str):
        return []

    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    found: List[str] = []

    for phrase in SUSPICIOUS_PHRASES:
        # Use word boundaries around the phrase so partial words don't falsely match.
        pattern = r"\b" + re.escape(phrase) + r"\b"
        if re.search(pattern, normalized):
            found.append(phrase)

    return sorted(found)
