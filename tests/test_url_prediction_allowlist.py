import unittest

from src.url_prediction import is_allowlisted_url, load_allowlist_domains


class AllowlistMatchingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.domains = frozenset({"google.com"})

    def test_exact_domain_is_known(self) -> None:
        self.assertTrue(is_allowlisted_url("google.com", self.domains))

    def test_www_prefix_is_ignored(self) -> None:
        self.assertTrue(
            is_allowlisted_url("https://www.google.com", self.domains)
        )

    def test_lone_root_slash_is_known(self) -> None:
        self.assertTrue(
            is_allowlisted_url("https://www.google.com/", self.domains)
        )

    def test_lookalike_subdomain_is_not_known(self) -> None:
        self.assertFalse(
            is_allowlisted_url("google.com.evil.test", self.domains)
        )

    def test_other_google_subdomain_is_not_known(self) -> None:
        self.assertFalse(
            is_allowlisted_url("mail.google.com", self.domains)
        )

    def test_user_information_host_is_not_known(self) -> None:
        self.assertFalse(
            is_allowlisted_url("google.com@evil.test", self.domains)
        )

    def test_typo_domain_is_not_known(self) -> None:
        self.assertFalse(is_allowlisted_url("g00gle.com", self.domains))

    def test_path_query_and_port_are_not_known(self) -> None:
        for url in (
            "https://google.com?next=/",
            "https://google.com:443",
        ):
            with self.subTest(url=url):
                self.assertFalse(is_allowlisted_url(url, self.domains))

    def test_real_path_is_not_known(self) -> None:
        self.assertFalse(
            is_allowlisted_url("https://www.google.com/login", self.domains)
        )

    def test_user_hosting_domain_is_not_known_even_if_listed(self) -> None:
        hosted_domain = frozenset({"tenant.github.io"})
        self.assertFalse(
            is_allowlisted_url("tenant.github.io", hosted_domain)
        )

    def test_tranco_allowlist_includes_google_and_excludes_shared_hosting(self) -> None:
        domains = load_allowlist_domains()
        self.assertIn("google.com", domains)
        self.assertNotIn("github.io", domains)
        self.assertNotIn("tenant.github.io", domains)


if __name__ == "__main__":
    unittest.main()
