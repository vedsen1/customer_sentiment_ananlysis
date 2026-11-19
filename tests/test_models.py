"""Tests for supervised sentiment model pipelines and data preparation."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from feedback_sentiment.config import (
    LABEL_COLUMN,
    MODEL_TEXT_COLUMN,
    NAIVE_BAYES_PIPELINE_PATH,
    LOGISTIC_REGRESSION_PIPELINE_PATH,
    SENTIMENT_LABELS,
)
from feedback_sentiment.models import (
    create_logistic_regression_pipeline,
    create_naive_bayes_pipeline,
    load_model_pipeline,
    predict_sentiment,
    prepare_model_split,
    save_model_pipeline,
    train_model_pipeline,
)


def make_balanced_reviews(rows_per_class: int = 6) -> pd.DataFrame:
    """Build distinct synthetic review language for all configured labels."""
    phrases = {
        "negative": ("poor quality", "uncomfortable fit", "terrible fabric"),
        "neutral": ("average quality", "ordinary fit", "standard fabric"),
        "positive": ("excellent quality", "comfortable fit", "beautiful fabric"),
    }
    records = []
    for label in SENTIMENT_LABELS:
        for index in range(rows_per_class):
            records.append(
                {
                    MODEL_TEXT_COLUMN: f"{phrases[label][index % 3]} item{index}",
                    LABEL_COLUMN: label,
                }
            )
    return pd.DataFrame(records)


def test_model_factories_build_configured_pipelines():
    naive_bayes = create_naive_bayes_pipeline()
    logistic = create_logistic_regression_pipeline()

    assert isinstance(naive_bayes, Pipeline)
    assert naive_bayes.steps[0][0] == "tfidf"
    assert isinstance(naive_bayes.named_steps["classifier"], MultinomialNB)
    assert naive_bayes.named_steps["classifier"].alpha == 1.0
    assert isinstance(logistic.named_steps["classifier"], LogisticRegression)
    assert logistic.named_steps["classifier"].max_iter == 1000
    assert logistic.named_steps["classifier"].random_state == 42


@pytest.mark.parametrize(
    "factory",
    [create_naive_bayes_pipeline, create_logistic_regression_pipeline],
)
def test_training_and_prediction_support_all_labels(factory):
    frame = make_balanced_reviews()
    train_text, test_text, train_labels, test_labels = prepare_model_split(frame)
    pipeline = train_model_pipeline(
        factory(), train_text.tolist(), train_labels.tolist()
    )

    predictions = predict_sentiment(pipeline, test_text.tolist())

    assert len(predictions) == len(test_labels)
    assert set(predictions).issubset(set(SENTIMENT_LABELS))
    assert set(pipeline.named_steps["classifier"].classes_) == set(SENTIMENT_LABELS)


def test_prepare_model_split_is_reproducible_stratified_and_non_mutating():
    frame = make_balanced_reviews(rows_per_class=20)
    original = frame.copy(deep=True)

    split_a = prepare_model_split(frame)
    split_b = prepare_model_split(frame)

    pd.testing.assert_series_equal(split_a[0], split_b[0])
    pd.testing.assert_series_equal(split_a[1], split_b[1])
    pd.testing.assert_frame_equal(frame, original)
    assert len(split_a[1]) == pytest.approx(len(frame) * 0.2, abs=1)
    assert set(split_a[0].index).isdisjoint(set(split_a[1].index))
    assert split_a[2].index.equals(split_a[0].index)
    assert split_a[3].index.equals(split_a[1].index)
    for label in SENTIMENT_LABELS:
        assert split_a[2].value_counts(normalize=True)[label] == pytest.approx(
            split_a[3].value_counts(normalize=True)[label], abs=0.01
        )


def test_split_drops_missing_or_blank_text_and_missing_labels():
    frame = make_balanced_reviews()
    frame.loc[0, MODEL_TEXT_COLUMN] = None
    frame.loc[1, MODEL_TEXT_COLUMN] = "   "
    frame.loc[2, LABEL_COLUMN] = np.nan

    train_text, test_text, train_labels, test_labels = prepare_model_split(frame)

    assert len(train_text) + len(test_text) == len(frame) - 3
    assert not train_text.isna().any()
    assert not test_text.isna().any()
    assert not train_labels.isna().any()
    assert not test_labels.isna().any()


def test_split_rejects_missing_columns_unknown_labels_and_empty_data():
    with pytest.raises(ValueError, match="missing required columns"):
        prepare_model_split(pd.DataFrame({"review": ["nice"]}))
    invalid_labels = make_balanced_reviews()
    invalid_labels.loc[0, LABEL_COLUMN] = "mixed"
    with pytest.raises(ValueError, match="unsupported sentiment labels"):
        prepare_model_split(invalid_labels)
    missing_class = make_balanced_reviews().loc[
        lambda data: data[LABEL_COLUMN].ne("neutral")
    ]
    with pytest.raises(ValueError, match="missing configured sentiment labels"):
        prepare_model_split(missing_class)
    with pytest.raises(ValueError, match="No rows"):
        prepare_model_split(
            pd.DataFrame(
                {
                    MODEL_TEXT_COLUMN: ["", None],
                    LABEL_COLUMN: ["positive", "negative"],
                }
            )
        )


def test_pipeline_fits_vocabulary_on_training_text_only():
    training_text = [
        "soft dress fits well",
        "soft dress fits nicely",
        "comfortable fabric feels soft",
        "poor dress feels scratchy",
        "uncomfortable fabric feels rough",
        "terrible fit and poor quality",
        "average fit and standard fabric",
        "ordinary dress with average quality",
        "standard fabric and ordinary fit",
    ]
    training_labels = [
        "positive",
        "positive",
        "positive",
        "negative",
        "negative",
        "negative",
        "neutral",
        "neutral",
        "neutral",
    ]
    held_out_text = ["quasar fabric feels soft"]
    pipeline = train_model_pipeline(
        create_naive_bayes_pipeline(), training_text, training_labels
    )

    test_predictions = predict_sentiment(pipeline, held_out_text)

    assert len(test_predictions) == 1
    assert "quasar" not in pipeline.named_steps["tfidf"].vocabulary_


@pytest.mark.parametrize(
    ("factory", "artifact_name"),
    [
        (create_naive_bayes_pipeline, NAIVE_BAYES_PIPELINE_PATH.name),
        (create_logistic_regression_pipeline, LOGISTIC_REGRESSION_PIPELINE_PATH.name),
    ],
)
def test_saved_pipeline_loads_and_preserves_predictions(
    factory, artifact_name, tmp_path
):
    frame = make_balanced_reviews()
    train_text, test_text, train_labels, _ = prepare_model_split(frame)
    pipeline = train_model_pipeline(
        factory(), train_text.tolist(), train_labels.tolist()
    )
    before = predict_sentiment(pipeline, test_text.tolist())
    artifact = save_model_pipeline(pipeline, tmp_path / artifact_name)
    loaded = load_model_pipeline(artifact)

    assert artifact.is_file()
    assert predict_sentiment(loaded, test_text.tolist()) == before


def test_invalid_training_and_prediction_inputs_are_reported():
    pipeline = create_naive_bayes_pipeline()
    with pytest.raises(ValueError, match="same number"):
        train_model_pipeline(pipeline, ["review"], ["positive", "negative"])
    with pytest.raises(ValueError, match="no rows"):
        train_model_pipeline(pipeline, [], [])
    with pytest.raises(ValueError, match="at least two"):
        train_model_pipeline(pipeline, ["review one", "review two"], ["positive"] * 2)
    with pytest.raises(ValueError, match="empty collection"):
        predict_sentiment(pipeline, [])
    with pytest.raises(ValueError, match="greater than zero"):
        create_naive_bayes_pipeline(alpha=0)
    with pytest.raises(ValueError, match="at least one"):
        create_logistic_regression_pipeline(max_iter=0)
