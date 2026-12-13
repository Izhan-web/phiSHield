import unittest

from app import combined_email_verdict, extract_email_links


class EmailLinkExtractionTests(unittest.TestCase):
    def test_extracts_http_and_www_links_and_strips_trailing_punctuation(self) -> None:
        email = (
            "Visit https://example.com/login?next=home, then www.other.test/path. "
            "Or open bare.example.org/path."
        )

        self.assertEqual(
            extract_email_links(email),
            [
                "https://example.com/login?next=home",
                "www.other.test/path",
                "bare.example.org/path",
            ],
        )

    def test_removes_duplicate_links_and_preserves_first_seen_order(self) -> None:
        email = "https://one.test, https://two.test; https://one.test."

        self.assertEqual(
            extract_email_links(email),
            ["https://one.test", "https://two.test"],
        )

    def test_handles_many_links_without_truncating(self) -> None:
        links = [f"https://site{index}.test/path" for index in range(120)]

        self.assertEqual(extract_email_links(" ".join(links)), links)

    def test_does_not_extract_email_addresses_as_links(self) -> None:
        self.assertEqual(
            extract_email_links(
                "Contact user@example.com or john.doe@example.com."
            ),
            [],
        )

    def test_ignores_filenames_and_dotted_sentence_text(self) -> None:
        self.assertEqual(
            extract_email_links("Attached report.pdf. Friday.Thanks"),
            [],
        )

    def test_finds_real_bare_domain_but_not_unknown_suffix(self) -> None:
        self.assertEqual(
            extract_email_links("Visit example.com or archive.example.co.uk."),
            ["example.com", "archive.example.co.uk"],
        )


class CombinedEmailVerdictTests(unittest.TestCase):
    def test_phishing_email_is_not_cancelled_by_trusted_list_result(self) -> None:
        link_results = [
            {"prediction": "Known site", "result_source": "allowlist"},
            {"prediction": "Legitimate", "result_source": "model"},
        ]

        self.assertEqual(
            combined_email_verdict("Phishing", link_results),
            "High risk",
        )

    def test_phishing_link_flags_legitimate_email(self) -> None:
        link_results = [
            {"prediction": "Legitimate"},
            {"prediction": "Phishing"},
        ]

        self.assertEqual(
            combined_email_verdict("Legitimate", link_results),
            "High risk",
        )

    def test_legitimate_results_use_non_safety_verdict(self) -> None:
        self.assertEqual(
            combined_email_verdict(
                "Legitimate",
                [{"prediction": "Known site"}],
            ),
            "No phishing detected",
        )


if __name__ == "__main__":
    unittest.main()
