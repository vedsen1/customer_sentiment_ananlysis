"""Training, prediction, and persistence helpers for sentiment classifiers."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from feedback_sentiment.config import (
    LABEL_COLUMN,
    LOGISTIC_REGRESSION_MAX_ITER,
    MODEL_TEXT_COLUMN,
    NAIVE_BAYES_ALPHA,
    RANDOM_STATE,
    SENTIMENT_LABELS,
    TEST_SIZE,
    TFIDF_MAX_DF,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    TFIDF_SUBLINEAR_TF,
)
from feedback_sentiment.tfidf_features import create_tfidf_vectorizer


def create_naive_bayes_pipeline(
    alpha: float = NAIVE_BAYES_ALPHA,
) -> Pipeline:
    """Create a TF-IDF and Multinomial Naive Bayes training pipeline."""
    if alpha <= 0:
        raise ValueError("alpha must be greater than zero")
    return Pipeline(
        [
            ("tfidf", create_tfidf_vectorizer()),
            ("classifier", MultinomialNB(alpha=alpha)),
        ]
    )


def create_logistic_regression_pipeline(
    max_iter: int = LOGISTIC_REGRESSION_MAX_ITER,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Create a TF-IDF and multiclass Logistic Regression pipeline."""
    if max_iter < 1:
        raise ValueError("max_iter must be at least one")
    return Pipeline(
        [
            ("tfidf", create_tfidf_vectorizer()),
            (
                "classifier",
                LogisticRegression(max_iter=max_iter, random_state=random_state),
            ),
        ]
    )


def prepare_model_split(
    df: pd.DataFrame,
    text_column: str = MODEL_TEXT_COLUMN,
    target_column: str = LABEL_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Clean required rows and return deterministic stratified train/test series."""
    required_columns = (text_column, target_column)
    missing_columns = [column for column in required_columns if column not in df]
    if missing_columns:
        raise ValueError(
            "Model dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than zero and less than one")

    data = df.loc[:, [text_column, target_column]].copy()
    valid_text = data[text_column].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    )
    valid_target = data[target_column].notna()
    data = data.loc[valid_text & valid_target].copy()

    unexpected_labels = sorted(
        str(label)
        for label in set(data[target_column]) - set(SENTIMENT_LABELS)
    )
    if unexpected_labels:
        raise ValueError(
            "Model dataset contains unsupported sentiment labels: "
            + ", ".join(unexpected_labels)
        )
    if data.empty:
        raise ValueError("No rows with non-empty text and sentiment labels remain")
    present_labels = set(data[target_column])
    missing_labels = sorted(set(SENTIMENT_LABELS) - present_labels)
    if missing_labels:
        raise ValueError(
            "Model dataset is missing configured sentiment labels: "
            + ", ".join(missing_labels)
        )
    if data[target_column].value_counts().min() < 2:
        raise ValueError("Each sentiment class needs at least two rows for stratification")

    train_df, test_df = train_test_split(
        data,
        test_size=test_size,
        random_state=random_state,
        stratify=data[target_column],
    )
    return (
        train_df[text_column].copy(),
        test_df[text_column].copy(),
        train_df[target_column].copy(),
        test_df[target_column].copy(),
    )


def train_model_pipeline(
    pipeline: Pipeline,
    texts: Sequence[str],
    labels: Sequence[str],
) -> Pipeline:
    """Fit a supplied text-classification pipeline on training rows only."""
    if len(texts) != len(labels):
        raise ValueError("texts and labels must have the same number of rows")
    if len(texts) == 0:
        raise ValueError("Cannot train a model with no rows")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Training texts must be non-empty strings")
    if any(pd.isna(label) for label in labels):
        raise ValueError("Training labels must not be missing")
    if not set(labels).issubset(SENTIMENT_LABELS):
        raise ValueError("Training labels must use the configured sentiment labels")
    if len(set(labels)) < 2:
        raise ValueError("Training labels must include at least two sentiment classes")
    pipeline.fit(texts, labels)
    return pipeline


def predict_sentiment(pipeline: Pipeline, texts: Sequence[str]) -> list[str]:
    """Predict sentiment labels with a fitted text-classification pipeline."""
    if len(texts) == 0:
        raise ValueError("Cannot predict sentiment for an empty collection")
    if any(not isinstance(text, str) for text in texts):
        raise TypeError("Prediction texts must be strings")
    check_is_fitted(pipeline)
    return [str(label) for label in pipeline.predict(texts)]


def save_model_pipeline(pipeline: Pipeline, path: Path) -> Path:
    """Save a fitted pipeline, including its vectorizer and classifier."""
    check_is_fitted(pipeline)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)
    return output_path


def load_model_pipeline(path: Path) -> Pipeline:
    """Load a joblib model pipeline and verify its type and fitted state."""
    loaded: Any = joblib.load(Path(path))
    if not isinstance(loaded, Pipeline):
        raise TypeError("Saved model artifact is not a scikit-learn Pipeline")
    check_is_fitted(loaded)
    return loaded


def tfidf_configuration() -> dict[str, Any]:
    """Return the shared Phase 4 vectorizer settings for training metadata."""
    return {
        "max_features": TFIDF_MAX_FEATURES,
        "min_df": TFIDF_MIN_DF,
        "max_df": TFIDF_MAX_DF,
        "ngram_range": list(TFIDF_NGRAM_RANGE),
        "sublinear_tf": TFIDF_SUBLINEAR_TF,
        "stop_words": None,
    }
