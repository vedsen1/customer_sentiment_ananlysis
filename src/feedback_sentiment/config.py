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

# -- Project root ---------------------------------------------------------------
# Resolves to the repo root (two levels up from this file inside src/feedback_sentiment/).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# -- Directory constants ---------------------------------------------------------
# Every directory the project uses, derived from PROJECT_ROOT.
DATA_RAW_DIR        = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR  = PROJECT_ROOT / "data" / "processed"
DATA_SAMPLE_DIR     = PROJECT_ROOT / "data" / "sample"
MODELS_DIR          = PROJECT_ROOT / "models"
REPORTS_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

# -- Dataset file constants -----------------------------------------------------
# The raw CSV file must be downloaded manually from Kaggle and placed here.
# See docs/DATASET.md for download instructions.
RAW_DATASET_FILENAME = "Womens Clothing E-Commerce Reviews.csv"
RAW_DATASET_PATH     = DATA_RAW_DIR / RAW_DATASET_FILENAME

# -- Expected column names ------------------------------------------------------
# These match the column headers in the Kaggle dataset.
TEXT_COLUMN        = "Review Text"
RATING_COLUMN      = "Rating"
TITLE_COLUMN       = "Title"
DIVISION_COLUMN    = "Division Name"
DEPARTMENT_COLUMN  = "Department Name"
CLASS_COLUMN       = "Class Name"
RECOMMENDED_COLUMN = "Recommended IND"

# -- ML experiment constants ----------------------------------------------------
# Fixed random seed for reproducibility across all experiments.
RANDOM_STATE = 42
# Fraction of data reserved for the test set (80 % train / 20 % test split).
TEST_SIZE    = 0.2

# -- Sentiment label constants -------------------------------------------------
# The three classes used throughout the project (order: negative to positive).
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

# -- Cleaned data and report constants -----------------------------------------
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
    "negative": "#f87171",
    "neutral": "#fbbf24",
    "positive": "#4ade80",
}

# Separate source text for lexicon analysis from normalized text for ML features.
LIGHT_TEXT_COLUMN = "text_light"
NORMALIZED_TEXT_COLUMN = "text_normalized"
PREPROCESSED_DATASET_PATH = DATA_PROCESSED_DIR / "reviews_preprocessed.csv"
PREPROCESSING_REPORT_PATH = REPORTS_METRICS_DIR / "preprocessing_report.json"

# The 0.05 default follows the VADER authors' convention and is reused for
# TextBlob so the lexicon methods are comparable; it is documented, not tuned.
VADER_THRESHOLD = 0.05
TEXTBLOB_THRESHOLD = 0.05
THRESHOLD_GRID = [0.05, 0.1, 0.2, 0.3]
LEXICON_RESULTS_PATH = DATA_PROCESSED_DIR / "reviews_lexicon.csv"
LEXICON_METRICS_PATH = REPORTS_METRICS_DIR / "lexicon_metrics.json"
LEXICON_EXAMPLES_PATH = REPORTS_METRICS_DIR / "lexicon_disagreements.csv"

# -- TF-IDF feature engineering ------------------------------------------------
# Bigrams capture short phrases such as "not flattering"; sublinear TF limits
# the influence of repeated words, while document-frequency filters remove rare
# noise and terms appearing in nearly every review.
TFIDF_MAX_FEATURES = 20_000
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_SUBLINEAR_TF = True
TFIDF_REPORT_PATH = REPORTS_METRICS_DIR / "tfidf_analysis.json"
TFIDF_COMPARISON_FIGURE_PATH = REPORTS_FIGURES_DIR / "tfidf_representation_comparison.png"
TFIDF_LIGHT_VECTORIZER_PATH = MODELS_DIR / "tfidf_light.joblib"
TFIDF_NORMALIZED_VECTORIZER_PATH = MODELS_DIR / "tfidf_normalized.joblib"

# -- Supervised sentiment models ------------------------------------------------
# Normalized text is the primary ML input: it is tokenized, lemmatized, and
# retains negations. Prior lexicon scores were close across views, so no claim
# is made that this representation is already more accurate.
MODEL_TEXT_COLUMN = NORMALIZED_TEXT_COLUMN
NAIVE_BAYES_ALPHA = 1.0
LOGISTIC_REGRESSION_MAX_ITER = 1000
NAIVE_BAYES_PIPELINE_PATH = MODELS_DIR / "naive_bayes_pipeline.joblib"
LOGISTIC_REGRESSION_PIPELINE_PATH = MODELS_DIR / "logistic_regression_pipeline.joblib"
MODEL_TRAINING_METADATA_PATH = REPORTS_METRICS_DIR / "model_training_metadata.json"

# -- Model evaluation -----------------------------------------------------------
MODEL_COMPARISON_REPORT_PATH = REPORTS_METRICS_DIR / "model_comparison.json"
NAIVE_BAYES_CLASSIFICATION_REPORT_PATH = (
    REPORTS_METRICS_DIR / "naive_bayes_classification_report.json"
)
LOGISTIC_REGRESSION_CLASSIFICATION_REPORT_PATH = (
    REPORTS_METRICS_DIR / "logistic_regression_classification_report.json"
)
CROSS_VALIDATION_REPORT_PATH = REPORTS_METRICS_DIR / "cross_validation_results.json"
NAIVE_BAYES_ERRORS_PATH = REPORTS_METRICS_DIR / "naive_bayes_errors.csv"
LOGISTIC_REGRESSION_ERRORS_PATH = (
    REPORTS_METRICS_DIR / "logistic_regression_errors.csv"
)
CLASS_DISTRIBUTION_REPORT_PATH = REPORTS_METRICS_DIR / "class_distribution.json"
CONFIDENCE_ANALYSIS_REPORT_PATH = REPORTS_METRICS_DIR / "confidence_analysis.json"
EVALUATION_CONFUSION_FIGURES = {
    "Multinomial Naive Bayes": REPORTS_FIGURES_DIR / "naive_bayes_confusion_matrix.png",
    "Logistic Regression": REPORTS_FIGURES_DIR / "logistic_regression_confusion_matrix.png",
}
MODEL_PERFORMANCE_FIGURE_PATH = REPORTS_FIGURES_DIR / "model_performance_comparison.png"
PER_CLASS_F1_FIGURE_PATH = REPORTS_FIGURES_DIR / "per_class_f1_comparison.png"
CLASS_DISTRIBUTION_FIGURE_PATH = REPORTS_FIGURES_DIR / "model_class_distribution.png"
CROSS_VALIDATION_FIGURE_PATH = REPORTS_FIGURES_DIR / "cross_validation_comparison.png"
CONFIDENCE_FIGURE_PATH = REPORTS_FIGURES_DIR / "model_confidence_analysis.png"
CROSS_VALIDATION_FOLDS = 5
HIGH_CONFIDENCE_THRESHOLD = 0.8
LOW_CONFIDENCE_THRESHOLD = 0.55

# -- Phase 8: Controlled model-improvement experiments -------------------------
# Decision criteria for Experiment 1 (class_weight="balanced") declared BEFORE
# seeing any experiment results.
# Criterion 1: mean macro-F1 gain (balanced minus baseline) >= MIN_MACRO_F1_GAIN.
# Criterion 2: balanced beats baseline on >= MIN_FOLD_WINS of 15 folds on macro-F1.
# Criterion 3: mean positive-class F1 drop (baseline minus balanced) <= MAX_POSITIVE_F1_DROP.
REPORTS_DIR = PROJECT_ROOT / "reports"
EXPERIMENT_DIR = REPORTS_DIR / "experiments" / "exp01_class_weight"
CV_N_SPLITS = 5
CV_N_REPEATS = 3
MIN_MACRO_F1_GAIN = 0.01
MIN_FOLD_WINS = 12
MAX_POSITIVE_F1_DROP = 0.03

# -- Phase 8, Experiment 2: TF-IDF parameter exploration ----------------------
EXP02_DIR = REPORTS_DIR / "experiments" / "exp02_tfidf"
EXP02_NGRAM_RANGES = [(1, 1), (1, 2)]
EXP02_MIN_DF_VALUES = [1, 2, 3, 5]
EXP02_MAX_DF_VALUES = [0.90, 0.95, 1.0]
EXP02_SUBLINEAR_TF_VALUES = [True, False]
EXP02_MAX_FEATURES_VALUES = [10_000, 20_000, 30_000]

