"""Tests for shared evaluation utilities and visualizations."""

import json

import numpy as np
import pandas as pd

from feedback_sentiment.config import LABEL_COLUMN, REVIEW_ID_COLUMN, SENTIMENT_LABELS
from feedback_sentiment.data_loader import make_train_test_split
from feedback_sentiment.evaluation import (
    compare_agreement,
    evaluate_predictions,
    plot_confusion_matrices,
    plot_metric_comparison,
    plot_scores_by_rating,
    save_metrics_json,
)


def test_evaluate_predictions_perfect_results():
    labels = ["positive", "negative", "neutral"]

    result = evaluate_predictions(labels, labels)

    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0
    assert result["confusion_matrix"] == [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]


def test_evaluate_predictions_per_class_metrics_and_matrix_orientation():
    y_true = ["positive", "positive", "negative", "neutral"]
    y_pred = ["positive", "negative", "negative", "neutral"]

    result = evaluate_predictions(y_true, y_pred)

    assert result["accuracy"] == 0.75
    assert result["per_class"]["negative"]["precision"] == 0.5
    assert result["per_class"]["negative"]["recall"] == 1.0
    assert result["confusion_matrix"] == [
        [1, 0, 0],
        [0, 1, 0],
        [1, 0, 1],
    ]


def test_compare_agreement_for_identical_predictions():
    predictions = ["positive", "negative", "neutral"]

    result = compare_agreement(predictions, predictions)

    assert result["agreement_rate"] == 1.0
    assert result["cohens_kappa"] == 1.0
    assert result["crosstab"]["neutral"]["neutral"] == 1


def test_make_train_test_split_is_stratified_disjoint_and_repeatable():
    per_class = 500
    df = pd.DataFrame(
        {
            REVIEW_ID_COLUMN: range(per_class * len(SENTIMENT_LABELS)),
            LABEL_COLUMN: [
                label for label in SENTIMENT_LABELS for _ in range(per_class)
            ],
        }
    )

    train_a, test_a = make_train_test_split(df)
    train_b, test_b = make_train_test_split(df)

    assert set(train_a[REVIEW_ID_COLUMN]).isdisjoint(test_a[REVIEW_ID_COLUMN])
    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(test_a, test_b)
    assert abs(len(test_a) / len(df) - 0.2) < 0.01
    for label in SENTIMENT_LABELS:
        full_share = df[LABEL_COLUMN].eq(label).mean()
        test_share = test_a[LABEL_COLUMN].eq(label).mean()
        assert abs(full_share - test_share) <= 0.01


def test_evaluation_plots_write_nonempty_png_files(tmp_path):
    metrics = evaluate_predictions(
        ["positive", "negative", "neutral", "positive"],
        ["positive", "negative", "positive", "neutral"],
    )
    confusion_path = plot_confusion_matrices(
        {"Test method": metrics["confusion_matrix"]},
        tmp_path / "confusion.png",
    )
    comparison_path = plot_metric_comparison(
        {"Test method": metrics},
        tmp_path / "comparison.png",
    )
    score_df = pd.DataFrame(
        {
            "Rating": [1, 2, 4, 5],
            "vader": [-0.8, -0.2, 0.4, 0.8],
            "textblob": [-0.7, -0.1, 0.3, 0.9],
        }
    )
    score_path = plot_scores_by_rating(
        score_df,
        {"VADER": "vader", "TextBlob": "textblob"},
        tmp_path / "scores.png",
    )

    for path in (confusion_path, comparison_path, score_path):
        assert path.is_file()
        assert path.stat().st_size > 0


def test_save_metrics_json_converts_numpy_values(tmp_path):
    path = save_metrics_json(
        {"count": np.int64(4), "score": np.float64(0.25), "flag": np.bool_(True)},
        tmp_path / "metrics" / "values.json",
    )

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "count": 4,
        "score": 0.25,
        "flag": True,
    }
