"""Tests for sentiment-preserving and normalized review text."""

import numpy as np
import pandas as pd
import pytest

from feedback_sentiment.config import (
    CLEAN_DATASET_PATH,
    LABEL_COLUMN,
    LIGHT_TEXT_COLUMN,
    NORMALIZED_TEXT_COLUMN,
    TEXT_COLUMN,
)
from feedback_sentiment.data_loader import load_preprocessed_reviews, save_preprocessed_reviews
from feedback_sentiment.preprocessing import (
    KEEP_WORDS,
    expand_contractions,
    get_stopwords,
    light_clean_text,
    normalize_text,
    normalize_to_tokens,
    preprocess_dataframe,
    preprocessing_walkthrough,
)


def test_light_clean_text_preserves_sentiment_signals_and_removes_markup():
    cleaned = light_clean_text(
        "  I\u2019m SO happy!!! \U0001f60a &amp; <b>great</b> "
        "https://example.com/path www.shop.test  "
    )

    assert cleaned == "I'm SO happy!!! \U0001f60a & great"


@pytest.mark.parametrize("value", [None, float("nan"), np.nan, 42])
def test_light_clean_text_returns_empty_for_non_string_values(value):
    assert light_clean_text(value) == ""


def test_expand_contractions_handles_negations_typos_and_other_suffixes():
    assert "do not" in expand_contractions("don't")
    assert expand_contractions("can't") == "can not"
    assert expand_contractions("won't") == "will not"
    assert expand_contractions("dont") == "do not"
    assert expand_contractions("it's") == "it"


def test_stopwords_preserve_negations_contrast_and_intensity_words():
    stopword_set = get_stopwords()

    for word in ("not", "no", "nor", "but", "too", "very"):
        assert word not in stopword_set
    for word in ("the", "and", "is"):
        assert word in stopword_set
    assert KEEP_WORDS.issuperset(
        {
            "no", "nor", "not", "never", "none", "nothing",
            "but", "too", "very", "against", "only",
        }
    )


def test_normalize_text_keeps_negation_and_lemmatizes_with_part_of_speech():
    assert "not" in normalize_text("I do not like it")
    assert {"not", "good"}.issubset(set(normalize_to_tokens("not good")))
    assert normalize_text("the and") == ""
    assert "dress" in normalize_to_tokens("dresses")
    assert "love" in normalize_to_tokens("loved")
    assert "fit" in normalize_to_tokens("fits")
    assert normalize_text("") == ""
    assert normalize_text(None) == ""

    normalized = normalize_text("I do not like 2 dresses!!!")
    assert normalized == normalized.lower()
    assert not any(character.isdigit() or not character.isalpha() and character != " " for character in normalized)


def test_preprocess_dataframe_adds_two_columns_without_mutating_input():
    original = pd.DataFrame(
        {
            TEXT_COLUMN: ["I don't like it!", None],
            LABEL_COLUMN: ["negative", "neutral"],
        }
    )
    unchanged = original.copy(deep=True)

    processed = preprocess_dataframe(original)

    assert len(processed) == len(original)
    assert list(processed.columns) == [
        TEXT_COLUMN,
        LABEL_COLUMN,
        LIGHT_TEXT_COLUMN,
        NORMALIZED_TEXT_COLUMN,
    ]
    assert processed[TEXT_COLUMN].tolist() == original[TEXT_COLUMN].tolist()
    assert processed[LIGHT_TEXT_COLUMN].tolist() == ["I don't like it!", ""]
    assert "not" in processed.loc[0, NORMALIZED_TEXT_COLUMN].split()
    pd.testing.assert_frame_equal(original, unchanged)


def test_preprocessing_walkthrough_returns_expected_stages_in_order():
    stages = preprocessing_walkthrough("I don't like it!")

    assert list(stages) == [
        "original",
        "light_cleaned",
        "lowercased_and_expanded",
        "tokens",
        "pos_tags",
        "after_stopword_removal",
        "lemmas",
        "final_text",
    ]
    assert "do not" in stages["lowercased_and_expanded"]
    assert "not" in stages["final_text"].split()


def test_preprocessed_save_load_restores_empty_strings(tmp_path):
    path = tmp_path / "nested" / "preprocessed.csv"
    df = pd.DataFrame(
        {
            TEXT_COLUMN: ["review", "empty normalized text"],
            LIGHT_TEXT_COLUMN: ["review", "empty normalized text"],
            NORMALIZED_TEXT_COLUMN: ["review", ""],
        }
    )

    saved_path = save_preprocessed_reviews(df, path)
    loaded = load_preprocessed_reviews(saved_path)

    assert loaded[NORMALIZED_TEXT_COLUMN].tolist() == ["review", ""]
    assert not loaded[NORMALIZED_TEXT_COLUMN].isna().any()


@pytest.mark.skipif(
    not CLEAN_DATASET_PATH.is_file(), reason="Cleaned real dataset is not present"
)
def test_preprocess_first_200_cleaned_reviews():
    clean = pd.read_csv(CLEAN_DATASET_PATH, encoding="utf-8").head(200)
    processed = preprocess_dataframe(clean)

    assert len(processed) == 200
    assert not processed[[LIGHT_TEXT_COLUMN, NORMALIZED_TEXT_COLUMN]].isna().any().any()
    assert not processed[LIGHT_TEXT_COLUMN].str.contains(
        r"http|<", case=False, regex=True
    ).any()
    assert processed[NORMALIZED_TEXT_COLUMN].eq("").mean() < 0.05
