"""Tests for sentiment scoring through VADER and TextBlob."""

import pandas as pd
import pytest

from feedback_sentiment.config import (
    CLEAN_DATASET_PATH,
    LIGHT_TEXT_COLUMN,
    PREPROCESSED_DATASET_PATH,
    RATING_COLUMN,
)
from feedback_sentiment.data_loader import load_preprocessed_reviews
from feedback_sentiment.lexicon_sentiment import (
    add_lexicon_scores,
    score_to_label,
    textblob_polarity,
    vader_scores,
)


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.05, "positive"),
        (-0.05, "negative"),
        (0.049, "neutral"),
        (0, "neutral"),
    ],
)
def test_score_to_label_uses_inclusive_symmetric_threshold(score, expected):
    assert score_to_label(score, 0.05) == expected


@pytest.mark.parametrize("threshold", [0, -0.1])
def test_score_to_label_rejects_nonpositive_threshold(threshold):
    with pytest.raises(ValueError, match="greater than zero"):
        score_to_label(0.1, threshold)


def test_vader_scores_capture_positive_negative_negation_and_emphasis():
    positive, negative, negated, emphatic, plain = vader_scores(
        [
            "I love this dress, it fits perfectly!",
            "Terrible quality, I hate it.",
            "this is not good",
            "GREAT!!!",
            "great",
        ]
    )

    assert positive > 0.05
    assert negative < -0.05
    assert negated < 0
    assert emphatic > plain


def test_textblob_polarity_and_non_string_input():
    positive, negative, missing = textblob_polarity(
        ["I absolutely love this beautiful dress.", "I hate this awful item.", None]
    )

    assert positive > 0
    assert negative < 0
    assert missing == 0.0


def test_add_lexicon_scores_adds_four_columns_without_mutating_input():
    original = pd.DataFrame(
        {LIGHT_TEXT_COLUMN: ["great fit!", None], "other": [1, 2]}
    )
    unchanged = original.copy(deep=True)

    scored = add_lexicon_scores(original)

    new_columns = set(scored.columns) - set(original.columns)
    assert new_columns == {
        "vader_compound",
        "vader_label",
        "textblob_polarity",
        "textblob_label",
    }
    assert len(scored) == len(original)
    assert scored.loc[1, "vader_compound"] == 0
    assert scored.loc[1, "textblob_polarity"] == 0
    pd.testing.assert_frame_equal(original, unchanged)


@pytest.mark.skipif(
    not PREPROCESSED_DATASET_PATH.is_file(),
    reason="Preprocessed real dataset is not present",
)
def test_rating_five_has_higher_mean_lexicon_scores_than_rating_one():
    from feedback_sentiment.lexicon_sentiment import add_lexicon_scores

    real_reviews = load_preprocessed_reviews().head(2000)
    scored = add_lexicon_scores(real_reviews)
    rating_one = scored.loc[scored[RATING_COLUMN].eq(1)]
    rating_five = scored.loc[scored[RATING_COLUMN].eq(5)]

    assert rating_five["vader_compound"].mean() > rating_one["vader_compound"].mean()
    assert rating_five["textblob_polarity"].mean() > rating_one["textblob_polarity"].mean()
