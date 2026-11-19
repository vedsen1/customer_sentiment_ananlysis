"""Tests for the lexicon analysis workflow helpers."""

import pandas as pd

from feedback_sentiment.config import (
    LABEL_COLUMN,
    RATING_COLUMN,
    REVIEW_ID_COLUMN,
    TEXT_COLUMN,
)
from scripts.run_lexicon_analysis import _sample_examples


def test_sample_examples_preserves_original_review_text():
    scored = pd.DataFrame(
        {
            REVIEW_ID_COLUMN: [1, 2],
            RATING_COLUMN: [1, 5],
            LABEL_COLUMN: ["negative", "positive"],
            "vader_label": ["negative", "neutral"],
            "textblob_label": ["positive", "neutral"],
            TEXT_COLUMN: ["VADER disagreement review", "Shared error review"],
        }
    )

    examples = _sample_examples(scored)

    assert set(examples["example_type"]) == {
        "methods_disagree",
        "agree_but_both_wrong",
    }
    assert set(examples[TEXT_COLUMN]) == {
        "VADER disagreement review",
        "Shared error review",
    }
