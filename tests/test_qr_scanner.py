import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.qr_scanner import scan_qr_image


class QRScannerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.image_dir = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_qr_image(self, text: str, filename: str) -> Path:
        image = cv2.QRCodeEncoder_create().encode(text)
        image = cv2.copyMakeBorder(
            image,
            4,
            4,
            4,
            4,
            cv2.BORDER_CONSTANT,
            value=255,
        )
        image = cv2.resize(
            image,
            None,
            fx=8,
            fy=8,
            interpolation=cv2.INTER_NEAREST,
        )
        image_path = self.image_dir / filename
        self.assertTrue(cv2.imwrite(str(image_path), image))
        return image_path

    def test_decoded_web_link_is_sent_to_url_predictor(self) -> None:
        url = "https://example.com/login"
        image_path = self._write_qr_image(url, "web-link.png")
        prediction = {
            "prediction": "Legitimate",
            "result_source": "model",
            "phishing_probability": 0.1,
        }

        with patch("src.qr_scanner.predict_url", return_value=prediction) as predict:
            result = scan_qr_image(image_path)

        predict.assert_called_once_with(url)
        self.assertEqual(result.decoded_url, url)
        self.assertEqual(result.prediction, prediction)

    def test_cached_url_resources_are_passed_to_predictor(self) -> None:
        url = "https://example.com/login"
        image_path = self._write_qr_image(url, "cached-resources.png")
        pipeline = object()
        allowlist_domains = frozenset({"example.com"})

        with patch("src.qr_scanner.predict_url") as predict:
            scan_qr_image(
                image_path,
                pipeline=pipeline,
                allowlist_domains=allowlist_domains,
            )

        predict.assert_called_once_with(
            url,
            pipeline=pipeline,
            allowlist_domains=allowlist_domains,
        )

    def test_blank_image_reports_no_qr_code(self) -> None:
        image_path = self.image_dir / "blank.png"
        image = np.full((200, 200), 255, dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(image_path), image))

        result = scan_qr_image(image_path)

        self.assertEqual(result.message, "No QR code found in the image.")
        self.assertIsNone(result.prediction)

    def test_missing_image_reports_unreadable_file(self) -> None:
        image_path = self.image_dir / "missing.png"

        result = scan_qr_image(image_path)

        self.assertIn("Could not read image file", result.message)
        self.assertIsNone(result.prediction)

    def test_invalid_image_reports_unreadable_file(self) -> None:
        image_path = self.image_dir / "invalid.png"
        image_path.write_bytes(b"not an image")

        result = scan_qr_image(image_path)

        self.assertIn("Could not read image file", result.message)
        self.assertIsNone(result.prediction)

    def test_non_link_qr_content_is_not_sent_to_predictor(self) -> None:
        for content in ("plain text, not a link", "person@example.com"):
            with self.subTest(content=content):
                image_path = self._write_qr_image(content, "text.png")

                with patch("src.qr_scanner.predict_url") as predict:
                    result = scan_qr_image(image_path)

                predict.assert_not_called()
                self.assertIn("does not contain a valid", result.message)
                self.assertIsNone(result.prediction)


if __name__ == "__main__":
    unittest.main()
