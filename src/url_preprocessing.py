"""Clean, balance, and domain-split URL phishing data without training a model."""

import re
from pathlib import Path
from typing import Dict, Tuple
from urllib.parse import urlsplit

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import tldextract


PROJECT_ROOT = Path(__file__).resolve().parents[1]
URL_DATA_DIR = PROJECT_ROOT / "data" / "url-dataset"
PHIUSIIL_PATH = URL_DATA_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
FAIZANN24_PATH = URL_DATA_DIR / "faizann24.csv"
OUTPUT_PATH = URL_DATA_DIR / "cleaned_urls.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.20
SPLIT_CANDIDATES = 100

SCHEME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
LABEL_NAMES = {0: "Legitimate", 1: "Phishing"}


def normalize_url(value: object) -> str:
    """Remove a scheme, leading www., and trailing slash characters from a URL."""
    if pd.isna(value):
        raise ValueError("A source row contains a missing URL.")

    url = str(value).strip()
    if not url:
        raise ValueError("A source row contains an empty URL.")

    url = SCHEME_PATTERN.sub("", url, count=1)
    if url.startswith("//"):
        url = url[2:]
    while url.lower().startswith("www."):
        url = url[4:]
    return url.rstrip("/")


def load_source_rows() -> pd.DataFrame:
    """Read only URL and label fields, retaining the requested source rows."""
    if not PHIUSIIL_PATH.is_file():
        raise FileNotFoundError(f"PhiUSIIL dataset not found: {PHIUSIIL_PATH}")
    if not FAIZANN24_PATH.is_file():
        raise FileNotFoundError(f"faizann24 dataset not found: {FAIZANN24_PATH}")

    phius_iil = pd.read_csv(PHIUSIIL_PATH, usecols=["URL", "label"])
    source_labels = pd.to_numeric(phius_iil["label"], errors="coerce")
    if source_labels.isna().any() or not source_labels.isin([0, 1]).all():
        raise ValueError("PhiUSIIL labels must all be 0 (phishing) or 1 (legitimate).")

    phius_iil = phius_iil.rename(columns={"URL": "url"})
    phius_iil["label"] = source_labels.map({0: 1, 1: 0}).astype(int)
    phius_iil["source"] = "PhiUSIIL"

    faizann24 = pd.read_csv(FAIZANN24_PATH, usecols=["url", "label"])
    good_mask = faizann24["label"].astype("string").str.strip().str.lower().eq("good")
    faizann24 = faizann24.loc[good_mask, ["url"]].copy()
    faizann24["label"] = 0
    faizann24["source"] = "faizann24"

    return pd.concat([phius_iil, faizann24], ignore_index=True)


def registered_domain_key(url: str, extractor: tldextract.TLDExtract) -> Tuple[str, bool]:
    """Return a PSL-aware registrable domain, or a host fallback if unavailable."""
    extracted = extractor(url)
    registered_domain = extracted.top_domain_under_public_suffix
    if registered_domain:
        return registered_domain.lower(), False

    host = urlsplit(f"//{url}").hostname
    if host:
        return host.lower(), True
    return f"unparsed:{url.lower()}", True


def remove_conflicts_and_duplicates(rows: pd.DataFrame) -> Tuple[pd.DataFrame, int, int]:
    """Drop normalized URLs with conflicting labels, then exact normalized duplicates."""
    labels_per_url = rows.groupby("url", sort=False)["label"].nunique()
    conflicting_urls = labels_per_url[labels_per_url > 1].index
    conflict_rows = int(rows["url"].isin(conflicting_urls).sum())
    rows = rows.loc[~rows["url"].isin(conflicting_urls)].copy()

    before_deduplication = len(rows)
    rows = rows.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    duplicate_rows = before_deduplication - len(rows)
    return rows, conflict_rows, duplicate_rows


def balance_legitimate_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep all phishing URLs and evenly sample legitimate URLs from both sources."""
    phishing = rows.loc[rows["label"] == 1]
    legitimate = rows.loc[rows["label"] == 0]
    phishing_count = len(phishing)
    per_source = phishing_count // 2
    sample_sizes = {
        "PhiUSIIL": per_source,
        "faizann24": per_source,
    }
    if phishing_count % 2:
        extra_source = (
            pd.Series(["PhiUSIIL", "faizann24"])
            .sample(n=1, random_state=RANDOM_STATE)
            .iloc[0]
        )
        sample_sizes[extra_source] += 1

    selected_legitimate = []
    for source in ("PhiUSIIL", "faizann24"):
        source_rows = legitimate.loc[legitimate["source"] == source]
        sample_size = sample_sizes[source]
        if len(source_rows) < sample_size:
            raise ValueError(
                f"Only {len(source_rows):,} unique legitimate URLs remain in "
                f"{source}; {sample_size:,} are needed."
            )
        selected_legitimate.append(
            source_rows.sample(n=sample_size, random_state=RANDOM_STATE)
        )

    balanced = pd.concat([phishing, *selected_legitimate], ignore_index=True)
    return balanced.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


def split_by_registered_domain(rows: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Choose a reproducible 80/20 group split without separating registered domains."""
    splitter = GroupShuffleSplit(
        n_splits=SPLIT_CANDIDATES,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    target_test_rows = round(len(rows) * TEST_SIZE)
    groups = rows["registered_domain"].to_numpy()
    best_indices = None
    best_difference = None

    for train_indices, test_indices in splitter.split(rows, groups=groups):
        difference = abs(len(test_indices) - target_test_rows)
        if best_difference is None or difference < best_difference:
            best_indices = (train_indices, test_indices)
            best_difference = difference

    if best_indices is None:
        raise RuntimeError("Unable to create a registered-domain group split.")

    train_indices, test_indices = best_indices
    split_rows = rows.copy()
    split_rows["split"] = "train"
    split_rows.loc[test_indices, "split"] = "test"

    train_domains = set(split_rows.loc[split_rows["split"] == "train", "registered_domain"])
    test_domains = set(split_rows.loc[split_rows["split"] == "test", "registered_domain"])
    if train_domains.intersection(test_domains):
        raise RuntimeError("A registered domain appears in both train and test splits.")

    return split_rows, len(test_indices)


def print_split_summary(rows: pd.DataFrame, fallback_count: int) -> None:
    """Print counts and URL-shape summaries for each label/source/split group."""
    print("\nCounts and URL summaries by label, source, and split")
    print("Label | Source | Split | Rows | Path % | www. % | Median length")
    for (label, source, split), group in rows.groupby(
        ["label", "source", "split"],
        sort=True,
    ):
        path_percent = group["has_path"].mean() * 100
        www_percent = group["has_www"].mean() * 100
        median_length = group["url_length"].median()
        print(
            f"{LABEL_NAMES[int(label)]} | {source} | {split} | {len(group):,} | "
            f"{path_percent:.2f}% | {www_percent:.2f}% | {median_length:.1f}"
        )
    print(f"URL rows grouped using host fallback (no PSL registered domain): {fallback_count:,}")


def main() -> None:
    """Create and save the balanced, normalized URL dataset; does not train a model."""
    rows = load_source_rows()
    rows["url"] = rows["url"].map(normalize_url)
    rows, conflict_rows, duplicate_rows = remove_conflicts_and_duplicates(rows)

    extractor = tldextract.TLDExtract(
        suffix_list_urls=(),
        cache_dir=None,
        fallback_to_snapshot=True,
        include_psl_private_domains=True,
    )
    domain_results = [
        registered_domain_key(url, extractor) for url in rows["url"]
    ]
    rows["registered_domain"] = [result[0] for result in domain_results]
    fallback_count = sum(result[1] for result in domain_results)

    balanced = balance_legitimate_rows(rows)
    balanced["has_path"] = balanced["url"].map(
        lambda url: bool(urlsplit(f"//{url}").path)
    )
    balanced["has_www"] = balanced["url"].str.lower().str.startswith("www.")
    balanced["url_length"] = balanced["url"].str.len()
    split_rows, test_count = split_by_registered_domain(balanced)

    output_columns = ["url", "label", "source", "registered_domain", "split"]
    output = split_rows[output_columns].copy()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False)

    print(f"Rows with conflicting normalized labels removed: {conflict_rows:,}")
    print(f"Duplicate normalized URL rows removed: {duplicate_rows:,}")
    print(f"Phishing URLs retained: {(output['label'] == 1).sum():,}")
    print(f"Legitimate URLs sampled: {(output['label'] == 0).sum():,}")
    legitimate_source_counts = output.loc[
        output["label"] == 0, "source"
    ].value_counts().to_dict()
    print(f"Legitimate sample by source: {legitimate_source_counts}")
    if (output["label"] == 1).sum() % 2:
        extra_source, _ = max(
            legitimate_source_counts.items(),
            key=lambda item: item[1],
        )
        print(
            "The phishing count is odd, so the legitimate source samples differ by "
            f"one URL; the extra sample is from {extra_source} (random_state=42)."
        )
    print(f"Train rows: {(output['split'] == 'train').sum():,}")
    print(f"Test rows: {test_count:,} ({test_count / len(output):.2%})")
    print(f"Saved cleaned dataset to: {OUTPUT_PATH}")
    print_split_summary(split_rows, fallback_count)


if __name__ == "__main__":
    main()
