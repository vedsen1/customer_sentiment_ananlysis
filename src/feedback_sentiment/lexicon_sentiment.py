"""Score review text with VADER and TextBlob lexicons."""

from typing import Any

import pandas as pd
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from feedback_sentiment.config import (
    LIGHT_TEXT_COLUMN,
    TEXTBLOB_THRESHOLD,
    VADER_THRESHOLD,
)


def score_to_label(score: float, threshold: float) -> str:
    """Convert a polarity score to a sentiment label using a symmetric threshold."""
    # A positive threshold keeps the neutral band meaningful and symmetric.
    if threshold <= 0:
        raise ValueError("threshold must be greater than zero")
    if score >= threshold:
        return "positive"
    if score <= -threshold:
        return "negative"
    return "neutral"


def vader_scores(texts: Any) -> list[float]:
    """Return VADER compound scores, treating missing or non-text values as empty."""
    # Construct one analyzer per batch because its lexicon is reused for every review.
    analyzer = SentimentIntensityAnalyzer()
    if isinstance(texts, str) or not hasattr(texts, "__iter__"):
        texts = [texts]
    return [
        float(analyzer.polarity_scores(text if isinstance(text, str) else "")["compound"])
        for text in texts
    ]


def textblob_polarity(texts: Any) -> list[float]:
    """Return TextBlob polarity scores for a batch, mapping non-text values to zero."""
    # Empty strings have neutral polarity, allowing rows to remain aligned in output.
    if isinstance(texts, str) or not hasattr(texts, "__iter__"):
        texts = [texts]
    return [
        float(TextBlob(text if isinstance(text, str) else "").sentiment.polarity)
        for text in texts
    ]


def add_lexicon_scores(
    df: pd.DataFrame, text_column: str = LIGHT_TEXT_COLUMN
) -> pd.DataFrame:
    """Return a copy containing scores and labels from both lexicon methods."""
    # LIGHT text retains capitals, exclamation marks, and negation apostrophes used by VADER.
    if text_column not in df.columns:
        raise KeyError(f"Text column {text_column!r} is not present in the DataFrame")
    scored = df.copy()
    texts = scored[text_column].tolist()
    vader_values = vader_scores(texts)
    textblob_values = textblob_polarity(texts)
    scored["vader_compound"] = vader_values
    scored["vader_label"] = [
        score_to_label(score, VADER_THRESHOLD) for score in vader_values
    ]
    scored["textblob_polarity"] = textblob_values
    scored["textblob_label"] = [
        score_to_label(score, TEXTBLOB_THRESHOLD) for score in textblob_values
    ]
    return scored
