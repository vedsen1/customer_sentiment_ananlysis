"""Load and clean the source review dataset for analysis."""

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from feedback_sentiment.config import (
    CLASS_COLUMN,
    CLEAN_DATASET_PATH,
    DEPARTMENT_COLUMN,
    DIVISION_COLUMN,
    LABEL_COLUMN,
    LIGHT_TEXT_COLUMN,
    RATING_COLUMN,
    RATING_TO_SENTIMENT,
    RAW_DATASET_PATH,
    RECOMMENDED_COLUMN,
    REVIEW_ID_COLUMN,
    NORMALIZED_TEXT_COLUMN,
    PREPROCESSED_DATASET_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    TEXT_COLUMN,
    TITLE_COLUMN,
    UNKNOWN_CATEGORY,
)


def load_raw_reviews(path: Path = RAW_DATASET_PATH) -> pd.DataFrame:
    """Read the UTF-8 raw CSV and validate its required text and rating columns."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Raw review dataset not found at {path}. "
            "See docs/DATASET.md for download instructions."
        )

    raw_df = pd.read_csv(path, encoding="utf-8")
    unnamed_columns = [
        column for column in raw_df.columns if str(column).startswith("Unnamed:")
    ]
    if unnamed_columns:
        raw_df = raw_df.drop(columns=unnamed_columns)

    missing_columns = [
        column
        for column in (TEXT_COLUMN, RATING_COLUMN)
        if column not in raw_df.columns
    ]
    if missing_columns:
        raise ValueError(
            "Raw review dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
    return raw_df


def add_sentiment_label(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with rating-derived sentiment labels added."""
    labeled_df = df.copy()
    labeled_df[LABEL_COLUMN] = pd.to_numeric(
        labeled_df[RATING_COLUMN], errors="coerce"
    ).map(RATING_TO_SENTIMENT)
    return labeled_df


def clean_reviews(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean review rows in the prescribed order and return an auditable report."""
    missing_columns = [
        column for column in (TEXT_COLUMN, RATING_COLUMN) if column not in raw_df
    ]
    if missing_columns:
        raise ValueError(
            "Review data is missing required columns: " + ", ".join(missing_columns)
        )

    clean_df = raw_df.copy()
    rows_raw = len(clean_df)

    # Remove blank text first so later row-removal counts have a clear, stable meaning.
    clean_df[TEXT_COLUMN] = clean_df[TEXT_COLUMN].astype("string").str.strip()
    text_present = clean_df[TEXT_COLUMN].notna() & clean_df[TEXT_COLUMN].ne("")
    removed_missing_text = int((~text_present).sum())
    clean_df = clean_df.loc[text_present].copy()

    # Validate ratings after text filtering; invalid and missing ratings cannot label a row.
    numeric_ratings = pd.to_numeric(clean_df[RATING_COLUMN], errors="coerce")
    valid_ratings = numeric_ratings.isin(RATING_TO_SENTIMENT)
    removed_invalid_rating = int((~valid_ratings).sum())
    clean_df = clean_df.loc[valid_ratings].copy()
    clean_df[RATING_COLUMN] = numeric_ratings.loc[valid_ratings].astype(int)

    # Keep rows with incomplete descriptive metadata and make those categories explicit.
    missing_values_filled: dict[str, int] = {}
    fill_values = {
        TITLE_COLUMN: "",
        DIVISION_COLUMN: UNKNOWN_CATEGORY,
        DEPARTMENT_COLUMN: UNKNOWN_CATEGORY,
        CLASS_COLUMN: UNKNOWN_CATEGORY,
    }
    for column, replacement in fill_values.items():
        if column not in clean_df.columns:
            clean_df[column] = pd.NA
        missing_values_filled[column] = int(clean_df[column].isna().sum())
        clean_df[column] = clean_df[column].fillna(replacement)

    # Derive labels from ratings before checking duplicate text for label conflicts.
    clean_df = add_sentiment_label(clean_df)

    # Count both duplicate definitions before text de-duplication so the report is auditable.
    duplicate_full_rows = int(clean_df.duplicated().sum())
    text_keys = clean_df[TEXT_COLUMN].str.strip().str.lower()
    duplicate_text_groups = pd.DataFrame(
        {"text_key": text_keys, LABEL_COLUMN: clean_df[LABEL_COLUMN]}
    ).groupby("text_key", sort=False)[LABEL_COLUMN].nunique()
    duplicate_text_groups_with_conflicting_labels = int(
        (duplicate_text_groups > 1).sum()
    )
    duplicate_text_mask = text_keys.duplicated(keep="first")
    removed_duplicate_text = int(duplicate_text_mask.sum())
    clean_df = clean_df.loc[~duplicate_text_mask].copy()

    # Stable row IDs make later saved samples easy to reference without changing review text.
    clean_df = clean_df.drop(columns=[REVIEW_ID_COLUMN], errors="ignore")
    clean_df = clean_df.reset_index(drop=True)
    clean_df.insert(0, REVIEW_ID_COLUMN, range(len(clean_df)))

    report = {
        "rows_raw": int(rows_raw),
        "removed_missing_text": removed_missing_text,
        "removed_invalid_rating": removed_invalid_rating,
        "duplicate_full_rows": duplicate_full_rows,
        "removed_duplicate_text": removed_duplicate_text,
        "duplicate_text_groups_with_conflicting_labels": (
            duplicate_text_groups_with_conflicting_labels
        ),
        "rows_clean": int(len(clean_df)),
        "missing_values_filled": missing_values_filled,
    }
    return clean_df, report


def save_clean_reviews(
    df: pd.DataFrame, path: Path = CLEAN_DATASET_PATH
) -> Path:
    """Save cleaned reviews as UTF-8 CSV, creating the parent directory if needed."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def load_clean_reviews(path: Path = CLEAN_DATASET_PATH) -> pd.DataFrame:
    """Read saved cleaned reviews or direct the user to the preparation script."""
    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Cleaned review dataset not found at {input_path}. "
            r"Run scripts\prepare_data.py first."
        )
    return pd.read_csv(input_path, encoding="utf-8")


def save_preprocessed_reviews(
    df: pd.DataFrame, path: Path = PREPROCESSED_DATASET_PATH
) -> Path:
    """Save both text views as UTF-8 CSV and create the destination directory."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def load_preprocessed_reviews(
    path: Path = PREPROCESSED_DATASET_PATH,
) -> pd.DataFrame:
    """Load preprocessed reviews and restore empty text values lost by CSV parsing."""
    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Preprocessed review dataset not found at {input_path}. "
            r"Run scripts\preprocess_data.py first."
        )
    df = pd.read_csv(input_path, encoding="utf-8")
    for column in (LIGHT_TEXT_COLUMN, NORMALIZED_TEXT_COLUMN):
        if column in df.columns:
            df[column] = df[column].fillna("")
    return df


def make_train_test_split(
    df: pd.DataFrame, label_column: str = LABEL_COLUMN
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one deterministic stratified split shared by all methods."""
    # A shared fixed split lets lexicon and later ML methods compare identical reviews.
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[label_column],
    )
    return train_df.copy(), test_df.copy()
