"""Phishield's Streamlit entry point and page navigation."""

from pathlib import Path

import streamlit as st

from src.streamlit_ui import (
    APP_STYLES,
    combined_email_verdict,
    extract_email_links,
)


PROJECT_ROOT = Path(__file__).resolve().parent
LOGO_PATH = PROJECT_ROOT / "assets" / "phishield-logo.svg"
PAGE_FILES = {
    "Home": "app_pages/home.py",
    "Email": "app_pages/email.py",
    "Link": "app_pages/link.py",
    "QR code": "app_pages/qr_code.py",
}


def main() -> None:
    """Configure branding, navigation, and the shared footer."""
    st.set_page_config(
        page_title="Phishield",
        page_icon=":material/shield:",
        layout="wide",
    )
    st.html(APP_STYLES)

    pages = [
        st.Page(
            page_path,
            title=label,
            icon=icon,
            default=label == "Home",
            help=help_text,
        )
        for label, page_path, icon, help_text in (
            (
                "Home",
                PAGE_FILES["Home"],
                ":material/home:",
                "Choose email, link, or QR code checking. This page explains the three options.",
            ),
            (
                "Email",
                PAGE_FILES["Email"],
                ":material/mail:",
                "Check an email and every unique written link it contains.",
            ),
            (
                "Link",
                PAGE_FILES["Link"],
                ":material/link:",
                "Classify a URL as text without opening it.",
            ),
            (
                "QR code",
                PAGE_FILES["QR code"],
                ":material/qr_code_2:",
                "Decode a QR image locally and classify any web link it contains.",
            ),
        )
    ]
    pages_by_label = {page.title: page for page in pages}
    page = st.navigation(pages, position="hidden")

    with st.container(horizontal=True, vertical_alignment="center", key="site_header"):
        st.image(str(LOGO_PATH), width=38, alt="Phishield shield logo")
        st.markdown("### Phishield")
        for label in PAGE_FILES:
            st.page_link(pages_by_label[label], label=label, width="content")

    page.run()

    with st.container(key="site_footer"):
        st.caption(
            "Results are estimates and can be wrong. Never paste passwords or private codes."
        )


if __name__ == "__main__":
    main()
