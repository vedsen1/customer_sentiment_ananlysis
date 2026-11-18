"""
config.py
=========
Project-wide constants for the Customer Feedback Sentiment Analysis project.

Rules:
- This file contains ONLY constants (no functions, no logic, no I/O).
- All paths are built from PROJECT_ROOT so the project is portable.
- Import this module anywhere you need a shared path or constant.
"""

from pathlib import Path

# ── Project root ───────────────────────────────────────────────────────────────
# Resolves to the repo root (two levels up from this file inside src/feedback_sentiment/).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ── Directory constants ────────────────────────────────────────────────────────
# Every directory the project uses, derived from PROJECT_ROOT.
DATA_RAW_DIR        = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR  = PROJECT_ROOT / "data" / "processed"
DATA_SAMPLE_DIR     = PROJECT_ROOT / "data" / "sample"
MODELS_DIR          = PROJECT_ROOT / "models"
REPORTS_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

# ── Dataset file constants ─────────────────────────────────────────────────────
# The raw CSV file must be downloaded manually from Kaggle and placed here.
# See docs/DATASET.md for download instructions.
RAW_DATASET_FILENAME = "Womens Clothing E-Commerce Reviews.csv"
RAW_DATASET_PATH     = DATA_RAW_DIR / RAW_DATASET_FILENAME

# ── Expected column names ──────────────────────────────────────────────────────
# These match the column headers in the Kaggle dataset.
TEXT_COLUMN        = "Review Text"
RATING_COLUMN      = "Rating"
TITLE_COLUMN       = "Title"
DIVISION_COLUMN    = "Division Name"
DEPARTMENT_COLUMN  = "Department Name"
CLASS_COLUMN       = "Class Name"
RECOMMENDED_COLUMN = "Recommended IND"

# ── ML experiment constants ────────────────────────────────────────────────────
# Fixed random seed for reproducibility across all experiments.
RANDOM_STATE = 42
# Fraction of data reserved for the test set (80 % train / 20 % test split).
TEST_SIZE    = 0.2

# ── Sentiment label constants ──────────────────────────────────────────────────
# The three classes used throughout the project (order: negative → positive).
SENTIMENT_LABELS = ["negative", "neutral", "positive"]

# Maps each star rating to a sentiment label.
# CAVEAT: Star-rating-based labels are a proxy for true sentiment.
# A 3-star review can carry mixed or genuinely neutral language,
# and 4- or 5-star reviews can still contain critical sentences.
# These labels will be used as the training signal; their quality
# affects every downstream model.
RATING_TO_SENTIMENT = {
    1: "negative",
    2: "negative",
    3: "neutral",
    4: "positive",
    5: "positive",
}

# ── Cleaned data and report constants ────────────────────────────────────────
LABEL_COLUMN = "sentiment"
REVIEW_ID_COLUMN = "review_id"
UNKNOWN_CATEGORY = "Unknown"
CLEAN_DATASET_PATH = DATA_PROCESSED_DIR / "reviews_clean.csv"
SAMPLE_DATASET_PATH = DATA_SAMPLE_DIR / "sample_reviews.csv"
CLEANING_REPORT_PATH = REPORTS_METRICS_DIR / "cleaning_report.json"
EDA_SUMMARY_PATH = REPORTS_METRICS_DIR / "eda_summary.json"
LABEL_NOISE_EXAMPLES_PATH = REPORTS_METRICS_DIR / "label_noise_examples.csv"

# Reuse the same class colors in every EDA visualization.
SENTIMENT_COLORS = {
    "negative": "#d62728",
    "neutral": "#7f7f7f",
    "positive": "#2ca02c",
}

# Separate source text for lexicon analysis from normalized text for ML features.
LIGHT_TEXT_COLUMN = "text_light"
NORMALIZED_TEXT_COLUMN = "text_normalized"
PREPROCESSED_DATASET_PATH = DATA_PROCESSED_DIR / "reviews_preprocessed.csv"
PREPROCESSING_REPORT_PATH = REPORTS_METRICS_DIR / "preprocessing_report.json"
