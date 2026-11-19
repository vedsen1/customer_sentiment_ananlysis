"""Tests for dashboard prediction, upload, and artifact helpers."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from feedback_sentiment.config import SENTIMENT_LABELS
from feedback_sentiment.dashboard import (
    load_dashboard_json,
    load_dashboard_pipeline,
    predict_single_review,
    predict_uploaded_reviews,
    preprocess_review_text,
)
from feedback_sentiment.preprocessing import light_clean_text, normalize_text


class FakePipeline:
    """Provide deterministic predictions without fitting a model in unit tests."""

    named_steps = {
        "classifier": SimpleNamespace(classes_=np.asarray(SENTIMENT_LABELS))
    }

    def __init__(self):
        self.received_texts = []

    def predict(self, texts):
        self.received_texts = list(texts)
        return np.asarray(["positive" if "great" in text else "neutral" for text in texts])

    def predict_proba(self, texts):
        return np.asarray(
            [
                [0.05, 0.1, 0.85] if "great" in text else [0.1, 0.8, 0.1]
                for text in texts
            ]
        )


def test_preprocess_review_reuses_existing_light_and_normalized_views():
    raw_review = "I can't recommend this dress! <b>Great fit.</b>"

    assert preprocess_review_text(raw_review) == normalize_text(
        light_clean_text(raw_review)
    )
    assert preprocess_review_text(None) is None
    assert preprocess_review_text("   ") is None


def test_single_prediction_returns_model_labels_and_probabilities():
    pipeline = FakePipeline()

    result = predict_single_review(pipeline, "This is a great dress!")

    assert result["sentiment"] == "positive"
    assert result["probabilities"] == {
        "negative": pytest.approx(0.05),
        "neutral": pytest.approx(0.1),
        "positive": pytest.approx(0.85),
    }
    assert pipeline.received_texts == [
        preprocess_review_text("This is a great dress!")
    ]


def test_single_prediction_rejects_empty_review_and_allows_unsupported_probabilities():
    pipeline = FakePipeline()
    with pytest.raises(ValueError, match="non-empty"):
        predict_single_review(pipeline, " ")

    pipeline.predict_proba = None
    assert predict_single_review(pipeline, "A review") == {
        "sentiment": "neutral",
        "probabilities": None,
    }


def test_batch_predictions_preserve_input_rows_and_handle_invalid_values():
    uploaded = pd.DataFrame(
        {
            "Review Text": ["A great dress", None, "   ", 42, "An average fit"],
            "Existing column": [1, 2, 3, 4, 5],
            "Predicted sentiment": ["keep"] * 5,
            "Prediction status": ["keep"] * 5,
        },
        index=[8, 8, 9, 10, 11],
    )
    original = uploaded.copy(deep=True)
    pipeline = FakePipeline()

    results, summary = predict_uploaded_reviews(uploaded, "Review Text", pipeline)

    assert results.index.equals(uploaded.index)
    assert results["Predicted sentiment (1)"].tolist() == [
        "positive",
        "Not predicted",
        "Not predicted",
        "Not predicted",
        "neutral",
    ]
    assert results["Prediction status (1)"].tolist() == [
        "Predicted",
        "Skipped: review must be non-empty text",
        "Skipped: review must be non-empty text",
        "Skipped: review must be non-empty text",
        "Predicted",
    ]
    assert summary == {
        "prediction_column": "Predicted sentiment (1)",
        "status_column": "Prediction status (1)",
        "valid_rows": 2,
        "invalid_rows": 3,
    }
    assert pipeline.received_texts == [
        preprocess_review_text("A great dress"),
        preprocess_review_text("An average fit"),
    ]
    pd.testing.assert_frame_equal(uploaded, original)
    pd.testing.assert_series_equal(results["Existing column"], uploaded["Existing column"])


def test_batch_prediction_validates_dataframe_and_selected_column():
    with pytest.raises(ValueError, match="DataFrame"):
        predict_uploaded_reviews([], "Review Text", FakePipeline())
    with pytest.raises(ValueError, match="does not exist"):
        predict_uploaded_reviews(pd.DataFrame({"review": ["hello"]}), "Review Text", FakePipeline())
    with pytest.raises(ValueError, match="at least one row"):
        predict_uploaded_reviews(pd.DataFrame(columns=["Review Text"]), "Review Text", FakePipeline())


def test_dashboard_loaders_report_missing_and_malformed_artifacts(tmp_path, monkeypatch):
    import feedback_sentiment.dashboard as dashboard

    missing_pipeline = tmp_path / "missing.joblib"
    monkeypatch.setitem(
        dashboard.DASHBOARD_MODEL_PIPELINES,
        "Logistic Regression",
        missing_pipeline,
    )
    with pytest.raises(FileNotFoundError, match="Logistic Regression"):
        load_dashboard_pipeline("Logistic Regression")

    missing_json = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError, match="evaluation report"):
        load_dashboard_json(missing_json)

    malformed_json = tmp_path / "malformed.json"
    malformed_json.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="valid JSON"):
        load_dashboard_json(malformed_json)

    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({"accuracy": 0.5}), encoding="utf-8")
    assert load_dashboard_json(report_path) == {"accuracy": 0.5}
