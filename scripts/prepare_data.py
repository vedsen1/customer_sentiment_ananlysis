"""Prepare the cleaned dataset and a small reproducible sample."""

import json
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="ascii", errors="replace")

from feedback_sentiment.config import (
    CLEANING_REPORT_PATH,
    CLEAN_DATASET_PATH,
    RANDOM_STATE,
    SAMPLE_DATASET_PATH,
)
from feedback_sentiment.data_loader import (
    clean_reviews,
    load_raw_reviews,
    save_clean_reviews,
)


def main() -> None:
    """Load, clean, save, and report on the raw review dataset."""
    raw_df = load_raw_reviews()
    clean_df, report = clean_reviews(raw_df)

    save_clean_reviews(clean_df, CLEAN_DATASET_PATH)
    sample_size = min(100, len(clean_df))
    sample_df = clean_df.sample(n=sample_size, random_state=RANDOM_STATE)
    SAMPLE_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(SAMPLE_DATASET_PATH, index=False, encoding="utf-8")

    CLEANING_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CLEANING_REPORT_PATH.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2, ensure_ascii=True)
        report_file.write("\n")

    print(f"Raw rows: {report['rows_raw']}")
    print(f"Clean rows: {report['rows_clean']}")
    print(f"Removed for missing review text: {report['removed_missing_text']}")
    print(f"Removed for invalid rating: {report['removed_invalid_rating']}")
    print(f"Removed duplicate review text: {report['removed_duplicate_text']}")
    print(f"Fully duplicated rows (informational): {report['duplicate_full_rows']}")
    print(
        "Duplicate-text groups with conflicting labels: "
        f"{report['duplicate_text_groups_with_conflicting_labels']}"
    )
    print(f"Saved cleaned dataset: {CLEAN_DATASET_PATH}")
    print(f"Saved sample ({sample_size} rows): {SAMPLE_DATASET_PATH}")
    print(f"Saved cleaning report: {CLEANING_REPORT_PATH}")


if __name__ == "__main__":
    main()
