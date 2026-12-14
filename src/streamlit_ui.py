"""Shared Streamlit pages and model-backed Phishield checks."""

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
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

APP_STYLES = """
<style>
.st-key-site_header {
    align-items: center;
    background: #ffffff;
    border-bottom: 1px solid #d9dff3;
    display: flex;
    gap: 0.6rem;
    margin-bottom: 0;
    padding: 0.65rem 0.9rem;
}
.st-key-site_header a {
    color: #0a1a4a;
    font-family: "JetBrains Mono", monospace;
    font-weight: 600;
    text-decoration: none;
}
a {
    font-family: "JetBrains Mono", monospace;
}
.st-key-page_content {
    margin-left: auto;
    margin-right: auto;
    max-width: 1120px;
    width: 100%;
}
.st-key-checker_content {
    margin-left: auto;
    margin-right: auto;
    max-width: 736px;
    width: 100%;
}
.st-key-landing_hero {
    background: #30adff;
    border: 0;
    border-radius: 0.9rem;
    color: #0a1a4a;
    padding: clamp(1.25rem, 4vw, 3rem);
}
.st-key-landing_hero h1 {
    color: #0a1a4a;
    font-size: clamp(2.6rem, 5vw, 4.4rem);
    line-height: 1.05;
}
.st-key-example_card,
.st-key-result_card {
    background: #ffffff;
    border: 0;
    border-radius: 0.85rem;
    color: #0a1a4a;
    padding: 1rem;
}
.st-key-example_risk {
    background: #ff5757;
    border-radius: 0.6rem;
    color: #0a1a4a;
    padding: 0.45rem 0.75rem;
}
.st-key-example_risk p {
    color: #0a1a4a;
}
.st-key-risk_banner {
    background: #ff5757;
    border: 0;
    border-radius: 0.8rem;
    color: #0a1a4a;
    padding: 0.75rem 1rem;
}
.st-key-risk_banner h3,
.st-key-risk_banner p {
    color: #0a1a4a;
}
.st-key-neutral_verdict {
    background: #ffffff;
    border: 1px solid #d9dff3;
    border-radius: 0.8rem;
    color: #0a1a4a;
    padding: 0.75rem 1rem;
}
.st-key-site_footer {
    background: #0a1a4a;
    border-radius: 0;
    color: #ffffff;
    margin-top: 2rem;
    padding: 0.8rem 1rem;
}
.st-key-site_footer p,
.st-key-site_footer span {
    color: #ffffff;
}
@media (max-width: 640px) {
    .st-key-site_header {
        flex-wrap: wrap;
        padding: 0.5rem;
    }
    .st-key-landing_hero {
        border-radius: 0.65rem;
        padding: 1.25rem;
    }
}
</style>
"""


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


def render_risk_verdict(verdict: str, message: str) -> None:
    """Display the combined verdict with the requested coral high-risk treatment."""
    if verdict == "High risk":
        with st.container(key="risk_banner"):
            st.subheader(verdict)
            st.write(message)
    else:
        with st.container(key="neutral_verdict"):
            st.subheader(verdict)
            st.write(message)


def render_url_result(
    url: str,
    result: Dict[str, object],
    card_key: str = "result_card",
) -> None:
    """Display a URL result without rendering the checked URL as a link."""
    with st.container(border=True, key=card_key):
        st.caption("Checked address (not opened)")
        st.code(url, language=None)

        prediction = result["prediction"]
        if prediction == "Known site":
            st.info(
                "Known site — this hostname is on the trusted list. "
                "That is not a guarantee that the page or its content is safe."
            )
        elif prediction == "Phishing":
            st.error("Phishing")
            st.warning(
                "Do not visit the site or enter passwords, payment details, "
                "or other sensitive information."
            )
        else:
            st.info(
                "The model classified this address as Legitimate. This is not "
                "a guarantee; independently verify the destination before "
                "sharing sensitive information."
            )

        probability = result.get("phishing_probability")
        if isinstance(probability, (int, float)):
            st.metric("Estimated phishing probability", f"{probability:.1%}")


def _show_load_error(error: Exception) -> None:
    st.error(f"Could not load Phishield's saved models or trusted list: {error}")


def render_home_page() -> None:
    """Render the Phishield landing page and real page-navigation buttons."""
    with st.container(key="page_content"):
        with st.container(key="landing_hero"):
            left, right = st.columns([1.1, 1], vertical_alignment="center")
            with left:
                st.title("Don't take the bait.")
                st.write(
                    "Check a suspicious email, link or QR code before you click it."
                )
                st.page_link(
                    "app_pages/email.py",
                    label="Check a message",
                    icon=":material/arrow_forward:",
                    width="content",
                )
            with right:
                with st.container(key="example_card"):
                    st.markdown("**Your account is suspended**")
                    st.write(
                        "Verify your password within 24 hours or lose access."
                    )
                    st.code("http://example-login.test/verify", language=None)
                    with st.container(key="example_risk"):
                        st.markdown("**High risk. Do not open this link.**")
                    st.caption("Example only")

        st.header("What did you receive?")
        routes = (
            (
                "An email",
                "Reads the wording and checks every written link inside it.",
                "app_pages/email.py",
                "Check email",
            ),
            (
                "A link",
                "Judges the address text without ever opening it.",
                "app_pages/link.py",
                "Check link",
            ),
            (
                "A QR code",
                "Reads the hidden link from your picture, then checks it.",
                "app_pages/qr_code.py",
                "Scan QR code",
            ),
        )
        for title, description, page, label in routes:
            with st.container(border=True):
                title_column, description_column, action_column = st.columns(
                    [1, 3, 1],
                    vertical_alignment="center",
                )
                title_column.subheader(title)
                description_column.write(description)
                action_column.page_link(
                    page,
                    label=label,
                    icon=":material/arrow_forward:",
                    width="stretch",
                )


def render_email_page() -> None:
    """Render email analysis, unique embedded-link checks, and combined verdict."""
    with st.container(key="checker_content"):
        st.title("Is this email a trap?")
        st.caption("Do not paste private information. Not tested on SMS.")
        with st.form("email_analysis"):
            email_text = st.text_area(
                "Email text",
                height=160,
                placeholder="Paste the email text you want to check.",
            )
            submitted = st.form_submit_button(
                "Check email",
                type="primary",
                width="stretch",
            )

        if not submitted:
            return
        if not email_text.strip():
            st.warning("Enter email text before analyzing.")
            return

        try:
            email_artifact = get_email_artifact()
            url_model, allowlist_domains = get_url_resources()
        except (FileNotFoundError, TypeError, ValueError) as error:
            _show_load_error(error)
            return

        result = predict_email(email_text, artifact=email_artifact)
        if result["status"] == "empty":
            st.warning(result["recommendation"])
            return

        st.subheader("Message")
        if result["prediction"] == "Phishing":
            st.error(result["prediction"])
        else:
            st.info(result["prediction"])

        confidence = result.get("confidence")
        if isinstance(confidence, (int, float)):
            st.metric("Model confidence", f"{confidence:.1%}")
        st.info(result["recommendation"])

        indicators = result["suspicious_indicators"]
        st.markdown("**Suspicious phrases**")
        if indicators:
            st.write(", ".join(indicators))
        else:
            st.write("No listed suspicious phrases found.")
        st.caption(INDICATOR_DISCLAIMER)

        links = extract_email_links(email_text)
        link_results = []
        if not links:
            st.info("No web links found in this email.")
        else:
            duplicate_count = len(EMAIL_LINK_PATTERN.findall(email_text)) - len(links)
            st.subheader(f"Links ({len(links)} unique)")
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

            for index, (link, link_result) in enumerate(
                zip(links, link_results),
                start=1,
            ):
                st.markdown(f"**Link {index}**")
                render_url_result(
                    link,
                    link_result,
                    card_key=f"email_link_{index}_result",
                )

        verdict = combined_email_verdict(result["prediction"], link_results)
        advice = (
            "Do not click links or share passwords."
            if verdict == "High risk"
            else "Results are estimates and can be wrong. Verify unexpected requests independently."
        )
        render_risk_verdict(verdict, advice)


def render_link_page() -> None:
    """Render the standalone URL checker."""
    with st.container(key="checker_content"):
        st.title("Is this link a trap?")
        st.caption("The address is classified as text and is never opened.")
        with st.form("url_analysis"):
            url = st.text_input("Link", placeholder="example.com")
            submitted = st.form_submit_button(
                "Check link",
                type="primary",
                width="stretch",
            )

        if not submitted:
            return
        if not url.strip():
            st.warning("Enter a link before analyzing.")
            return
        try:
            url_model, allowlist_domains = get_url_resources()
        except (FileNotFoundError, TypeError, ValueError) as error:
            _show_load_error(error)
            return

        result = predict_url(
            url.strip(),
            pipeline=url_model,
            allowlist_domains=allowlist_domains,
        )
        render_url_result(url.strip(), result)
        verdict = "High risk" if result["prediction"] == "Phishing" else "No phishing detected"
        render_risk_verdict(
            verdict,
            "Do not click or share sensitive information."
            if verdict == "High risk"
            else "Results are estimates and can be wrong.",
        )


def render_qr_page() -> None:
    """Render the QR image scanner and URL classification."""
    with st.container(key="checker_content"):
        st.title("Is this QR code a trap?")
        st.caption("The image is decoded locally. Any link found is never opened.")
        uploaded_image = st.file_uploader(
            "QR code image",
            type=("png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"),
            accept_multiple_files=False,
        )
        submitted = st.button(
            "Scan QR code",
            type="primary",
            width="stretch",
        )

        if not submitted:
            return
        if uploaded_image is None:
            st.warning("Upload an image before scanning.")
            return

        try:
            url_model, allowlist_domains = get_url_resources()
            with tempfile.TemporaryDirectory() as temporary_directory:
                suffix = Path(uploaded_image.name).suffix or ".img"
                image_path = Path(temporary_directory) / f"uploaded-image{suffix}"
                image_path.write_bytes(uploaded_image.getvalue())
                result: QRScanResult = scan_qr_image(
                    image_path,
                    pipeline=url_model,
                    allowlist_domains=allowlist_domains,
                )
        except (FileNotFoundError, TypeError, ValueError) as error:
            _show_load_error(error)
            return

        if result.prediction is None:
            st.warning(result.message)
            return

        render_url_result(result.decoded_url or "", result.prediction)
        verdict = (
            "High risk"
            if result.prediction["prediction"] == "Phishing"
            else "No phishing detected"
        )
        render_risk_verdict(
            verdict,
            "Do not open this link or share sensitive information."
            if verdict == "High risk"
            else "Results are estimates and can be wrong.",
        )
