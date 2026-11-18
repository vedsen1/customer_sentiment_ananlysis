"""Tests for Phase 2 dataset loading and cleaning."""

import pandas as pd
import pytest

from feedback_sentiment.config import (
    CLASS_COLUMN,
    DEPARTMENT_COLUMN,
    DIVISION_COLUMN,
    LABEL_COLUMN,
    RAW_DATASET_PATH,
    RATING_COLUMN,
    RATING_TO_SENTIMENT,
    RECOMMENDED_COLUMN,
    REVIEW_ID_COLUMN,
    TEXT_COLUMN,
    TITLE_COLUMN,
    UNKNOWN_CATEGORY,
)
from feedback_sentiment.data_loader import (
    add_sentiment_label,
    clean_reviews,
    load_raw_reviews,
)


def make_reviews(texts, ratings, **overrides):
    """Build the same minimum schema expected from the raw review CSV."""
    values = {
        TEXT_COLUMN: texts,
        RATING_COLUMN: ratings,
        TITLE_COLUMN: ["Title"] * len(texts),
        DIVISION_COLUMN: ["Division"] * len(texts),
        DEPARTMENT_COLUMN: ["Department"] * len(texts),
        CLASS_COLUMN: ["Class"] * len(texts),
        RECOMMENDED_COLUMN: [1] * len(texts),
    }
    values.update(overrides)
    return pd.DataFrame(values)


def test_add_sentiment_label_maps_ratings_without_mutating_input():
    original = pd.DataFrame({RATING_COLUMN: [1, 2, 3, 4, 5]})
    unchanged = original.copy(deep=True)

    labeled = add_sentiment_label(original)

    assert labeled[LABEL_COLUMN].tolist() == [
        RATING_TO_SENTIMENT[rating] for rating in range(1, 6)
    ]
    pd.testing.assert_frame_equal(original, unchanged)


def test_clean_reviews_removes_missing_and_whitespace_text():
    raw = make_reviews([" useful ", None, "  \t ", "another"], [5, 4, 3, 1])

    clean, report = clean_reviews(raw)

    assert clean[TEXT_COLUMN].tolist() == ["useful", "another"]
    assert report["removed_missing_text"] == 2
    assert report["rows_clean"] == 2


def test_clean_reviews_removes_invalid_ratings_and_uses_integer_dtype():
    raw = make_reviews(
        ["zero", "six", "missing", "text", "valid"],
        [0, 6, float("nan"), "abc", 2],
    )

    clean, report = clean_reviews(raw)

    assert clean[TEXT_COLUMN].tolist() == ["valid"]
    assert clean[RATING_COLUMN].tolist() == [2]
    assert pd.api.types.is_integer_dtype(clean[RATING_COLUMN])
    assert report["removed_invalid_rating"] == 4


def test_clean_reviews_deduplicates_text_case_and_whitespace_insensitively():
    raw = make_reviews(
        [" Dress ", "dress", "dress   ", "DRESS", "Different"],
        [5, 1, 5, 4, 3],
    )

    clean, report = clean_reviews(raw)

    assert clean[TEXT_COLUMN].tolist() == ["Dress", "Different"]
    assert report["removed_duplicate_text"] == 3
    assert clean[REVIEW_ID_COLUMN].tolist() == [0, 1]


def test_clean_reviews_counts_conflicting_duplicate_text_groups_once():
    raw = make_reviews(
        ["same", " SAME ", "same", "other", "OTHER"],
        [4, 1, 5, 3, 3],
    )

    _, report = clean_reviews(raw)

    assert report["duplicate_text_groups_with_conflicting_labels"] == 1


def test_clean_reviews_fills_missing_categories_without_dropping_rows():
    raw = make_reviews(
        ["review", "second"],
        [4, 2],
        **{
            TITLE_COLUMN: [None, "A title"],
            DEPARTMENT_COLUMN: [None, "Department"],
        },
    )

    clean, report = clean_reviews(raw)

    assert len(clean) == 2
    assert clean[TITLE_COLUMN].tolist() == ["", "A title"]
    assert clean[DEPARTMENT_COLUMN].tolist() == [UNKNOWN_CATEGORY, "Department"]
    assert report["missing_values_filled"][TITLE_COLUMN] == 1
    assert report["missing_values_filled"][DEPARTMENT_COLUMN] == 1


def test_cleaning_report_arithmetic_and_full_duplicate_count():
    raw = make_reviews(["repeat", " repeat ", "  ", "valid"], [4, 4, 3, 0])

    _, report = clean_reviews(raw)

    assert (
        report["rows_raw"]
        - report["removed_missing_text"]
        - report["removed_invalid_rating"]
        - report["removed_duplicate_text"]
        == report["rows_clean"]
    )
    assert report["duplicate_full_rows"] == 1


def test_load_raw_reviews_drops_unnamed_index_column(tmp_path):
    raw = make_reviews(["review"], [5])
    raw.insert(0, "Unnamed: 0", [23])
    path = tmp_path / "reviews.csv"
    raw.to_csv(path, index=False)

    loaded = load_raw_reviews(path)

    assert "Unnamed: 0" not in loaded.columns


def test_load_raw_reviews_names_missing_required_column(tmp_path):
    path = tmp_path / "missing-column.csv"
    pd.DataFrame({TEXT_COLUMN: ["review"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match=RATING_COLUMN):
        load_raw_reviews(path)


def test_load_raw_reviews_missing_file_points_to_dataset_documentation(tmp_path):
    missing_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="docs"):
        load_raw_reviews(missing_path)


@pytest.mark.skipif(not RAW_DATASET_PATH.is_file(), reason="Raw dataset is not present")
def test_cleaned_real_dataset_has_valid_labels_and_unique_text():
    clean, report = clean_reviews(load_raw_reviews())

    assert set(clean[LABEL_COLUMN]).issubset(set(RATING_TO_SENTIMENT.values()))
    assert clean[TEXT_COLUMN].str.strip().ne("").all()
    text_keys = clean[TEXT_COLUMN].str.strip().str.lower()
    assert not text_keys.duplicated().any()
    assert (
        clean[LABEL_COLUMN]
        == clean[RATING_COLUMN].map(RATING_TO_SENTIMENT)
    ).all()
    assert report["rows_clean"] <= report["rows_raw"]
