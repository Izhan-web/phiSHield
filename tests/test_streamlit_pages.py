import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"


class StreamlitNavigationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
        self.assertFalse(self.app.exception)

    def test_landing_page_shows_navigation_and_working_page_links(self) -> None:
        labels = [link.value for link in self.app.page_link]

        for label in ("Home", "Email", "Link", "QR code"):
            with self.subTest(label=label):
                self.assertIn(label, labels)
        for label in ("Check email", "Check link", "Scan QR code"):
            with self.subTest(label=label):
                self.assertIn(label, labels)

    def test_email_page_renders_email_checker_and_sms_warning(self) -> None:
        self.app.switch_page("app_pages/email.py").run()

        self.assertFalse(self.app.exception)
        self.assertTrue(any("Is this email a trap?" in title.value for title in self.app.title))
        self.assertEqual(len(self.app.text_area), 1)
        self.assertTrue(any("Not tested on SMS" in item.value for item in self.app.caption))

    def test_link_page_renders_non_opening_link_checker(self) -> None:
        self.app.switch_page("app_pages/link.py").run()

        self.assertFalse(self.app.exception)
        self.assertTrue(any("Is this link a trap?" in title.value for title in self.app.title))
        self.assertEqual(len(self.app.text_input), 1)
        self.assertTrue(any("never opened" in item.value for item in self.app.caption))

    def test_qr_page_renders_image_scanner(self) -> None:
        self.app.switch_page("app_pages/qr_code.py").run()

        self.assertFalse(self.app.exception)
        self.assertTrue(
            any("Is this QR code a trap?" in title.value for title in self.app.title)
        )
        self.assertEqual(len(self.app.file_uploader), 1)
        self.assertTrue(any(button.label == "Scan QR code" for button in self.app.button))

    def test_email_page_renders_checked_links_as_non_clickable_code(self) -> None:
        email_result = {
            "status": "ok",
            "prediction": "Phishing",
            "confidence": 0.95,
            "suspicious_indicators": ["verify your account"],
            "recommendation": "Do not click links or share passwords.",
        }
        url_result = {
            "prediction": "Known site",
            "result_source": "allowlist",
            "phishing_probability": None,
        }

        with (
            patch("src.streamlit_ui.get_email_artifact", return_value={}),
            patch(
                "src.streamlit_ui.get_url_resources",
                return_value=(object(), frozenset({"example.com"})),
            ),
            patch("src.streamlit_ui.predict_email", return_value=email_result),
            patch("src.streamlit_ui.predict_url", return_value=url_result),
        ):
            app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
            app.switch_page("app_pages/email.py").run()
            app.text_area[0].set_value("https://example.com/login")
            app.form_submit_button[0].click().run()

        self.assertFalse(app.exception)
        self.assertIn("https://example.com/login", [item.value for item in app.code])
        self.assertTrue(
            any("High risk" in item.value for item in app.subheader)
        )
        self.assertTrue(
            any("Known site" in item.value for item in app.info)
        )
        self.assertFalse(
            any("https://example.com/login" in str(item.value) for item in app.page_link)
        )


if __name__ == "__main__":
    unittest.main()
