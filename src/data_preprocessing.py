"""
Data Inspection and Preprocessing for Phishield (Email Phishing Detection).

Combines and cleans three verified sources without modifying any raw CSVs:
1. `data/email-dataset/Phishing_Email.csv` (core real-world emails)
2. `data/phishing-curated/Nazario.csv` (additional phishing emails)
3. `data/email-classification/full_dataset.csv` (`verify_code` and `updates` -> Legitimate)

Saves the unified, deduplicated, leak-free dataset to
`data/email-dataset/cleaned_emails_v2.csv`.
"""

import re
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


DEFAULT_RAW_PATH = Path("data/email-dataset/Phishing_Email.csv")
ALT_RAW_PATH = Path("data/email_dataset/Phishing_Email.csv")
DEFAULT_CLEANED_PATH = Path("data/email-dataset/cleaned_emails_v2.csv")
NAZARIO_RAW_PATH = Path("data/phishing-curated/Nazario.csv")
TRANSACTIONAL_RAW_PATH = Path("data/email-classification/full_dataset.csv")
REALISTIC_LEGIT_TRAIN_PATH = Path("data/email-classification/realistic_transactional_train_expanded.csv")
REALISTIC_PHISH_TRAIN_PATH = Path("data/email-classification/realistic_phishing_train_expanded.csv")
REALISTIC_BENCHMARK_PATH = Path("data/email-classification/realistic_benchmark_expanded.csv")

LABEL_MAPPING = {
    "Phishing Email": "Phishing",
    "Safe Email": "Legitimate",
}

BINARY_LABEL_MAPPING = {
    "Phishing": 1,
    "Legitimate": 0,
}


def resolve_raw_dataset_path(raw_path: Path = DEFAULT_RAW_PATH) -> Path:
    """Return the existing raw dataset path, checking both hyphen and underscore folders."""
    if raw_path.exists():
        return raw_path
    if ALT_RAW_PATH.exists():
        return ALT_RAW_PATH
    raise FileNotFoundError(
        f"Raw dataset not found at '{raw_path}' or '{ALT_RAW_PATH}'. "
        "Please place Phishing_Email.csv in data/email-dataset/."
    )


def clean_email_text(text: Any) -> str:
    """
    Normalize whitespace while preserving URLs, numbers, and punctuation
    (which often carry useful phishing signals).
    """
    if not isinstance(text, str):
        return ""
    cleaned = text.replace("\x00", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_key(text: str) -> str:
    """Lowercase and collapse whitespace for duplicate/overlap detection."""
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def _template_key(text: str) -> str:
    """Mask digits with '#' so synthetic template variations group together."""
    return re.sub(r"\d+", "#", _normalize_key(text))


def _load_clean_original(raw_path: Path = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """Load and clean the original Phishing_Email.csv in memory without modifying it."""
    resolved_raw = resolve_raw_dataset_path(raw_path)
    df = pd.read_csv(resolved_raw)

    unnamed_cols = [col for col in df.columns if str(col).startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    df = df[df["Email Type"].isin(LABEL_MAPPING)].dropna(subset=["Email Text"]).copy()
    df["label"] = df["Email Type"].map(LABEL_MAPPING)
    df["text"] = df["Email Text"].apply(clean_email_text)

    is_blank = df["text"] == ""
    is_literal_empty = df["text"].str.lower() == "empty"
    df = df[~(is_blank | is_literal_empty)].copy()
    df = df.drop_duplicates(subset=["text"], keep="first").copy()
    df["label_num"] = df["label"].map(BINARY_LABEL_MAPPING).astype(int)
    return df[["text", "label", "label_num"]].reset_index(drop=True)


def prepare_combined_dataset(
    raw_path: Path = DEFAULT_RAW_PATH,
    nazario_path: Path = NAZARIO_RAW_PATH,
    transactional_path: Path = TRANSACTIONAL_RAW_PATH,
    output_path: Path = DEFAULT_CLEANED_PATH,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Build the unified, leak-free dataset and save it to `output_path`.
    Original raw CSVs are never modified.
    """
    orig_df = _load_clean_original(raw_path)

    # Preserve the exact 80/20 stratified split (14,010 train / 3,503 orig_test)
    train_idx, test_idx = train_test_split(
        orig_df.index,
        test_size=0.20,
        stratify=orig_df["label_num"],
        random_state=random_state,
    )
    orig_train = orig_df.loc[train_idx].copy()
    orig_test = orig_df.loc[test_idx].copy()
    orig_train["source"] = "phishing_email_csv"
    orig_train["split"] = "train"
    orig_test["source"] = "phishing_email_csv"
    orig_test["split"] = "orig_test"

    seen_keys = set(orig_df["text"].map(_normalize_key))
    orig_test_keys = set(orig_test["text"].map(_normalize_key))

    # Clean Nazario.csv (Phishing)
    naz_raw = pd.read_csv(nazario_path, low_memory=False)
    is_mbox = naz_raw["subject"].fillna("").str.contains("FOLDER INTERNAL DATA", case=False)
    naz_body_norm = naz_raw["body"].fillna("").astype(str).map(_normalize_key)
    naz_clean = naz_raw[~is_mbox & (naz_body_norm != "")].copy()
    naz_clean["body_key"] = naz_clean["body"].astype(str).map(_normalize_key)
    naz_clean = naz_clean.drop_duplicates(subset=["body_key"], keep="first").copy()
    naz_clean["text"] = (
        naz_clean["subject"].fillna("").astype(str) + " " + naz_clean["body"].astype(str)
    ).map(clean_email_text)
    naz_clean["norm_key"] = naz_clean["text"].map(_normalize_key)
    naz_clean = naz_clean[~naz_clean["norm_key"].isin(seen_keys)].copy()
    naz_clean = naz_clean.drop_duplicates(subset=["norm_key"], keep="first").reset_index(drop=True)
    seen_keys.update(naz_clean["norm_key"])

    naz_train_idx, naz_test_idx = train_test_split(
        naz_clean.index, test_size=0.20, random_state=random_state
    )
    naz_clean["label"] = "Phishing"
    naz_clean["label_num"] = 1
    naz_clean["source"] = "nazario"
    naz_clean.loc[naz_train_idx, "split"] = "train"
    naz_clean.loc[naz_test_idx, "split"] = "nazario_test"

    # Clean full_dataset.csv (verify_code & updates -> Legitimate)
    ec_raw = pd.read_csv(transactional_path, low_memory=False)
    tx_df = ec_raw[ec_raw["category"].isin(["verify_code", "updates"])].copy()
    tx_df["text"] = tx_df["text"].astype(str).map(clean_email_text)
    has_braces = tx_df["text"].str.contains(r"\{[^}]+\}", regex=True)
    is_misleading = tx_df["text"].str.lower().str.contains(r"darkmarket|escrow", regex=True)
    tx_df = tx_df[~has_braces & ~is_misleading & (tx_df["text"] != "")].copy()
    tx_df["norm_key"] = tx_df["text"].map(_normalize_key)
    tx_df = tx_df[~tx_df["norm_key"].isin(seen_keys)].copy()
    tx_df = tx_df.drop_duplicates(subset=["norm_key"], keep="first").reset_index(drop=True)

    # Group by digit-masked template_key so synthetic variations stay in one split
    tx_df["template_key"] = tx_df["text"].map(_template_key)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    tx_train_idx, tx_test_idx = next(gss.split(tx_df, groups=tx_df["template_key"]))

    tx_df["label"] = "Legitimate"
    tx_df["label_num"] = 0
    tx_df["source"] = "hf_transactional"
    tx_df.loc[tx_train_idx, "split"] = "train"
    tx_df.loc[tx_test_idx, "split"] = "transactional_test"

    # Include balanced realistic modern training emails (240 Legitimate + 240 Phishing)
    extra_frames = []
    for path, src_name, lbl, lbl_num in [
        (REALISTIC_LEGIT_TRAIN_PATH, "realistic_legit_train", "Legitimate", 0),
        (REALISTIC_PHISH_TRAIN_PATH, "realistic_phish_train", "Phishing", 1),
    ]:
        if path.exists():
            ex_df = pd.read_csv(path)
            ex_df["text"] = ex_df["text"].astype(str).map(clean_email_text)
            ex_df["norm_key"] = ex_df["text"].map(_normalize_key)
            ex_df = ex_df[~ex_df["norm_key"].isin(seen_keys)].drop_duplicates(subset=["norm_key"], keep="first").copy()
            seen_keys.update(ex_df["norm_key"])
            ex_df["label"] = lbl
            ex_df["label_num"] = lbl_num
            ex_df["source"] = src_name
            ex_df["split"] = "train"
            extra_frames.append(ex_df)

    cols = ["text", "label", "label_num", "source", "split"]
    combined_df = pd.concat(
        [orig_train[cols], orig_test[cols], naz_clean[cols], tx_df[cols]] + [f[cols] for f in extra_frames],
        ignore_index=True,
    )

    train_keys = set(combined_df[combined_df["split"] == "train"]["text"].map(_normalize_key))
    test_keys = set(combined_df[combined_df["split"] != "train"]["text"].map(_normalize_key))
    overlap_count = len(train_keys.intersection(test_keys))
    orig_test_leak = len(train_keys.intersection(orig_test_keys))
    bench_leak = 0
    if REALISTIC_BENCHMARK_PATH.exists():
        bench_df = pd.read_csv(REALISTIC_BENCHMARK_PATH)
        bench_keys = set(bench_df["text"].astype(str).map(_normalize_key))
        bench_leak = len(train_keys.intersection(bench_keys))
    if overlap_count != 0 or orig_test_leak != 0 or bench_leak != 0:
        raise RuntimeError(
            f"Data leakage detected! overlap={overlap_count}, orig_test_leak={orig_test_leak}, bench_leak={bench_leak}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(output_path, index=False)

    split_counts = combined_df.groupby(["split", "label"]).size().to_dict()
    print("=== Cleaned Dataset Summary ===")
    print(f"Saved dataset to: {output_path}")
    print(f"Total records: {len(combined_df):,}")
    print(f"Split breakdown: {split_counts}")
    print(f"Train/Test overlap check: {overlap_count}")

    return {
        "total_records": len(combined_df),
        "split_counts": {f"{k[0]}_{k[1]}": int(v) for k, v in split_counts.items()},
        "overlap_count": overlap_count,
        "output_path": str(output_path),
    }


if __name__ == "__main__":
    prepare_combined_dataset()
