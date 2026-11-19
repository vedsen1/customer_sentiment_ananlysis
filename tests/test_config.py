"""
tests/test_config.py
====================
Unit tests for src/feedback_sentiment/config.py.

Run with:
    .venv\\Scripts\\python.exe -m pytest -v
"""

from pathlib import Path

import pytest

# Import all constants we intend to test.
from feedback_sentiment.config import (
    PROJECT_ROOT,
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    DATA_SAMPLE_DIR,
    MODELS_DIR,
    REPORTS_FIGURES_DIR,
    REPORTS_METRICS_DIR,
    CLEAN_DATASET_PATH,
    SAMPLE_DATASET_PATH,
    CLEANING_REPORT_PATH,
    EDA_SUMMARY_PATH,
    LABEL_NOISE_EXAMPLES_PATH,
    LIGHT_TEXT_COLUMN,
    NORMALIZED_TEXT_COLUMN,
    PREPROCESSED_DATASET_PATH,
    PREPROCESSING_REPORT_PATH,
    VADER_THRESHOLD,
    TEXTBLOB_THRESHOLD,
    THRESHOLD_GRID,
    LEXICON_RESULTS_PATH,
    LEXICON_METRICS_PATH,
    LEXICON_EXAMPLES_PATH,
    TFIDF_REPORT_PATH,
    TFIDF_COMPARISON_FIGURE_PATH,
    TFIDF_LIGHT_VECTORIZER_PATH,
    TFIDF_NORMALIZED_VECTORIZER_PATH,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_MAX_DF,
    TFIDF_NGRAM_RANGE,
    TFIDF_SUBLINEAR_TF,
    RATING_TO_SENTIMENT,
    SENTIMENT_LABELS,
    RANDOM_STATE,
)


# ── PROJECT_ROOT sanity checks ────────────────────────────────────────────────

def test_project_root_contains_pyproject_toml():
    """The repo root must contain pyproject.toml."""
    assert (PROJECT_ROOT / "pyproject.toml").is_file(), (
        f"pyproject.toml not found under PROJECT_ROOT ({PROJECT_ROOT})"
    )


def test_project_root_contains_requirements_txt():
    """The repo root must contain requirements.txt."""
    assert (PROJECT_ROOT / "requirements.txt").is_file(), (
        f"requirements.txt not found under PROJECT_ROOT ({PROJECT_ROOT})"
    )


# ── Directory constants ───────────────────────────────────────────────────────

DIRECTORY_CONSTANTS = [
    ("DATA_RAW_DIR",        DATA_RAW_DIR),
    ("DATA_PROCESSED_DIR",  DATA_PROCESSED_DIR),
    ("DATA_SAMPLE_DIR",     DATA_SAMPLE_DIR),
    ("MODELS_DIR",          MODELS_DIR),
    ("REPORTS_FIGURES_DIR", REPORTS_FIGURES_DIR),
    ("REPORTS_METRICS_DIR", REPORTS_METRICS_DIR),
]


@pytest.mark.parametrize("name,path", DIRECTORY_CONSTANTS)
def test_directory_constant_is_a_Path(name: str, path: object):
    """Every directory constant must be a pathlib.Path instance."""
    assert isinstance(path, Path), f"{name} is not a Path (got {type(path)})"


@pytest.mark.parametrize("name,path", DIRECTORY_CONSTANTS)
def test_directory_constant_is_under_project_root(name: str, path: Path):
    """Every directory constant must be a descendant of PROJECT_ROOT."""
    assert str(path).startswith(str(PROJECT_ROOT)), (
        f"{name} ({path}) is not located under PROJECT_ROOT ({PROJECT_ROOT})"
    )


# ── RATING_TO_SENTIMENT checks ────────────────────────────────────────────────

def test_rating_to_sentiment_has_keys_1_to_5():
    """The rating map must have exactly keys 1, 2, 3, 4, 5."""
    assert set(RATING_TO_SENTIMENT.keys()) == {1, 2, 3, 4, 5}


def test_rating_to_sentiment_values_are_valid_labels():
    """Every value in the rating map must appear in SENTIMENT_LABELS."""
    valid = set(SENTIMENT_LABELS)
    for rating, label in RATING_TO_SENTIMENT.items():
        assert label in valid, (
            f"RATING_TO_SENTIMENT[{rating}] = '{label}' is not in SENTIMENT_LABELS"
        )


# ── SENTIMENT_LABELS checks ───────────────────────────────────────────────────

def test_sentiment_labels_has_exactly_3_unique_entries():
    """SENTIMENT_LABELS must contain exactly 3 unique values."""
    assert len(set(SENTIMENT_LABELS)) == 3, (
        f"Expected 3 unique labels, got {len(set(SENTIMENT_LABELS))}: {SENTIMENT_LABELS}"
    )


# ── RANDOM_STATE check ────────────────────────────────────────────────────────

def test_random_state_is_an_int():
    """RANDOM_STATE must be a plain Python int."""
    assert isinstance(RANDOM_STATE, int), (
        f"RANDOM_STATE must be int, got {type(RANDOM_STATE)}"
    )


@pytest.mark.parametrize(
    "path_constant",
    [
        CLEAN_DATASET_PATH,
        SAMPLE_DATASET_PATH,
        CLEANING_REPORT_PATH,
        EDA_SUMMARY_PATH,
        LABEL_NOISE_EXAMPLES_PATH,
        PREPROCESSED_DATASET_PATH,
        PREPROCESSING_REPORT_PATH,
        LEXICON_RESULTS_PATH,
        LEXICON_METRICS_PATH,
        LEXICON_EXAMPLES_PATH,
        TFIDF_REPORT_PATH,
        TFIDF_COMPARISON_FIGURE_PATH,
        TFIDF_LIGHT_VECTORIZER_PATH,
        TFIDF_NORMALIZED_VECTORIZER_PATH,
    ],
)
def test_output_path_constants_are_under_project_root(path_constant: Path):
    """Every generated data and report file must stay inside the project."""
    assert path_constant.is_relative_to(PROJECT_ROOT)


def test_preprocessed_text_column_names_are_stable():
    """Saved Phase 3 text views use the documented column names."""
    assert LIGHT_TEXT_COLUMN == "text_light"
    assert NORMALIZED_TEXT_COLUMN == "text_normalized"


def test_lexicon_thresholds_are_positive_and_grid_is_sorted():
    """Documented lexicon thresholds remain positive and ordered."""
    assert VADER_THRESHOLD > 0
    assert TEXTBLOB_THRESHOLD > 0
    assert THRESHOLD_GRID == sorted(THRESHOLD_GRID)
    assert all(value > 0 for value in THRESHOLD_GRID)


def test_tfidf_configuration_is_sensible():
    """TF-IDF defaults constrain vocabulary and include phrase features."""
    assert TFIDF_MAX_FEATURES > 0
    assert TFIDF_MIN_DF >= 1
    assert 0 < TFIDF_MAX_DF <= 1
    assert TFIDF_NGRAM_RANGE == (1, 2)
    assert TFIDF_SUBLINEAR_TF is True
