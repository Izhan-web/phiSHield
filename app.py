"""Streamlit interface for Phishield email, URL, and QR analysis."""

import re
import tempfile
from pathlib import Path
from typing import Any, Dict, FrozenSet, Tuple

import streamlit as st
import tldextract
from sklearn.pipeline import Pipeline

from src.email_prediction import load_model_artifact, predict_email
from src.qr_scanner import QRScanResult, scan_qr_image
from src.suspicious_indicators import INDICATOR_DISCLAIMER
from src.url_prediction import (
    DEFAULT_ALLOWLIST_PATH,
    DEFAULT_MODEL_PATH as DEFAULT_URL_MODEL_PATH,
    load_allowlist_domains,
    load_model as load_url_model,
    predict_url,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_EMAIL_MODEL_PATH = PROJECT_ROOT / "models" / "email_phishing_model_final.pkl"
EMAIL_LINK_PATTERN = re.compile(
    r"""(?ix)
    (?<![\w@.])
    (?:
        (?P<explicit_link>https?://[^\s<>"']+|www\.[^\s<>"']+)
        | (?P<bare_domain>
            (?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,}
            (?::\d+)?
            (?:[/?#][^\s<>"']*)?
        )
    )
    """
)
TRAILING_LINK_PUNCTUATION = ".,;:!?)]}"
PUBLIC_SUFFIX_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=(),
    cache_dir=None,
    fallback_to_snapshot=True,
    include_psl_private_domains=True,
)


@st.cache_resource
def get_email_artifact() -> Dict[str, Any]:
    """Load and cache the saved email model artifact."""
    return load_model_artifact(DEFAULT_EMAIL_MODEL_PATH)


@st.cache_resource
def get_url_resources() -> Tuple[Pipeline, FrozenSet[str]]:
    """Load and cache the saved URL model and trusted-domain list."""
    return load_url_model(DEFAULT_URL_MODEL_PATH), load_allowlist_domains(
        DEFAULT_ALLOWLIST_PATH
    )


def extract_email_links(email_text: str) -> list[str]:
    """Extract unique web links in first-seen order."""
    links = []
    seen = set()
    for match in EMAIL_LINK_PATTERN.finditer(email_text):
        link = match.group(0).rstrip(TRAILING_LINK_PUNCTUATION)
        if match.group("bare_domain") is not None:
            hostname = re.split(r"[/?:#]", link, maxsplit=1)[0]
            if not PUBLIC_SUFFIX_EXTRACTOR(hostname).suffix:
                continue
        if link and link not in seen:
            links.append(link)
            seen.add(link)
    return links


def combined_email_verdict(
    email_prediction: str,
    link_results: list[Dict[str, object]],
) -> str:
    """Flag high risk if the email or any extracted link is phishing."""
    if email_prediction == "Phishing" or any(
        result.get("prediction") == "Phishing" for result in link_results
    ):
        return "High risk"
    return "No phishing detected"


def _show_url_result(url: str, result: Dict[str, object]) -> None:
    """Display a URL result without rendering the checked URL as a link."""
    st.caption("Checked URL (not opened):")
    st.code(url, language=None)

    prediction = result["prediction"]
    if prediction == "Known site":
        st.success("Known site (trusted list)")
        st.info(
            "This hostname is on the trusted list. That is not a guarantee that "
            "the page or its content is safe."
        )
    else:
        if prediction == "Phishing":
            st.error("Phishing")
            st.warning(
                "Do not visit the site or enter passwords, payment details, or "
                "other sensitive information."
            )
        else:
            st.success(str(prediction))
            st.info(
                "The model classified this URL as Legitimate. This is not a "
                "guarantee; avoid entering sensitive information unless you "
                "independently trust the destination."
            )

        probability = result.get("phishing_probability")
        if isinstance(probability, (int, float)):
            st.metric("Estimated phishing probability", f"{probability:.1%}")


def _render_email_tab(
    email_artifact: Dict[str, Any],
    url_model: Pipeline,
    allowlist_domains: FrozenSet[str],
) -> None:
    st.subheader("Check an email")
    st.caption("The email checker is trained and tested on email, not SMS.")
    with st.form("email_analysis"):
        email_text = st.text_area(
            "Paste email text",
            height=220,
            placeholder="Paste the email text you want to check.",
        )
        submitted = st.form_submit_button("Analyze email")

    if not submitted:
        return
    if not email_text.strip():
        st.warning("Enter email text before analyzing.")
        return

    result = predict_email(email_text, artifact=email_artifact)
    if result["status"] == "empty":
        st.warning(result["recommendation"])
        return

    prediction = result["prediction"]
    if prediction == "Phishing":
        st.error(prediction)
    else:
        st.success(prediction)

    confidence = result.get("confidence")
    if isinstance(confidence, (int, float)):
        st.metric("Model confidence", f"{confidence:.1%}")

    indicators = result["suspicious_indicators"]
    st.markdown("**Suspicious phrases**")
    if indicators:
        for indicator in indicators:
            st.write(f"- {indicator}")
    else:
        st.write("No listed suspicious phrases found.")
    st.caption(INDICATOR_DISCLAIMER)
    st.info(result["recommendation"])

    links = extract_email_links(email_text)
    link_results = []
    if not links:
        st.info("No web links found in this email.")
    else:
        duplicate_count = len(EMAIL_LINK_PATTERN.findall(email_text)) - len(links)
        st.markdown(f"**Links found: {len(links)} unique**")
        if duplicate_count:
            st.caption(
                f"Skipped {duplicate_count} duplicate link occurrence(s); "
                "each unique link is checked once."
            )

        for link in links:
            link_results.append(
                predict_url(
                    link,
                    pipeline=url_model,
                    allowlist_domains=allowlist_domains,
                )
            )

        with st.expander("Individual link results", expanded=True):
            for index, (link, link_result) in enumerate(
                zip(links, link_results),
                start=1,
            ):
                with st.container(border=True):
                    st.markdown(
                        f"**Link {index}: {link_result['prediction']}**"
                    )
                    _show_url_result(link, link_result)

    verdict = combined_email_verdict(result["prediction"], link_results)
    if verdict == "High risk":
        st.error(f"Combined verdict: {verdict}")
    else:
        st.success(f"Combined verdict: {verdict}")


def _render_url_tab(
    url_model: Pipeline,
    allowlist_domains: FrozenSet[str],
) -> None:
    st.subheader("Check a URL")
    st.caption("Phishield classifies the text only; it does not open the URL.")
    with st.form("url_analysis"):
        url = st.text_input("URL", placeholder="example.com")
        submitted = st.form_submit_button("Analyze URL")

    if not submitted:
        return
    if not url.strip():
        st.warning("Enter a URL before analyzing.")
        return

    result = predict_url(
        url.strip(),
        pipeline=url_model,
        allowlist_domains=allowlist_domains,
    )
    _show_url_result(url.strip(), result)


def _render_qr_tab(
    url_model: Pipeline,
    allowlist_domains: FrozenSet[str],
) -> None:
    st.subheader("Check a QR image")
    st.caption(
        "The QR code is decoded locally. Any web link it contains is classified "
        "but never opened."
    )
    uploaded_image = st.file_uploader(
        "Choose an image",
        type=("png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"),
        accept_multiple_files=False,
    )
    if uploaded_image is None:
        st.info("Upload an image to scan its QR code.")
        return

    if st.button("Scan QR image"):
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "uploaded-image"
            image_path.write_bytes(uploaded_image.getvalue())
            result: QRScanResult = scan_qr_image(
                image_path,
                pipeline=url_model,
                allowlist_domains=allowlist_domains,
            )

        if result.prediction is None:
            st.warning(result.message)
            return
        _show_url_result(result.decoded_url or "", result.prediction)


def main() -> None:
    st.set_page_config(page_title="Phishield", page_icon="🛡️")
    st.title("Phishield")
    st.write("Check email text, URLs, or QR-code images for phishing indicators.")

    try:
        email_artifact = get_email_artifact()
        url_model, allowlist_domains = get_url_resources()
    except (FileNotFoundError, TypeError, ValueError) as error:
        st.error(f"Could not load Phishield's saved models or trusted list: {error}")
        return

    email_tab, url_tab, qr_tab = st.tabs(("Email", "URL", "QR image"))
    with email_tab:
        _render_email_tab(email_artifact, url_model, allowlist_domains)
    with url_tab:
        _render_url_tab(url_model, allowlist_domains)
    with qr_tab:
        _render_qr_tab(url_model, allowlist_domains)


if __name__ == "__main__":
    main()
