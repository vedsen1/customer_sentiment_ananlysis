"""Tests for Phase 6 metrics, cross-validation, and diagnostic helpers."""

import json

import numpy as np
import pytest

from feedback_sentiment.config import SENTIMENT_LABELS
from feedback_sentiment.evaluation import (
    compare_classification_reports,
    cross_validate_pipelines,
    detailed_classification_metrics,
    extract_misclassifications,
    plot_class_distribution,
    plot_confidence_comparison,
    plot_confusion_matrices,
    plot_cross_validation,
    plot_model_comparison,
    plot_per_class_f1,
    save_metrics_json,
    summarize_prediction_confidence,
    verify_reconstructed_split,
)
from feedback_sentiment.models import (
    create_naive_bayes_pipeline,
    create_logistic_regression_pipeline,
)


def test_detailed_metrics_use_stable_label_order_and_macro_weighted_averages():
    actual = ["positive", "positive", "negative", "neutral"]
    predicted = ["positive", "negative", "negative", "neutral"]

    result = detailed_classification_metrics(actual, predicted)
    report = result["classification_report"]

    assert result["labels"] == SENTIMENT_LABELS
    assert result["confusion_matrix"] == [
        [1, 0, 0],
        [0, 1, 0],
        [1, 0, 1],
    ]
    assert report["accuracy"] == 0.75
    assert report["macro avg"]["f1-score"] == pytest.approx(
        np.mean([report[label]["f1-score"] for label in SENTIMENT_LABELS])
    )
    assert report["weighted avg"]["support"] == 4
    assert report["positive"]["support"] == 2


def test_metrics_reject_empty_misaligned_or_unknown_labels():
    with pytest.raises(ValueError, match="at least one sample"):
        detailed_classification_metrics([], [])
    with pytest.raises(ValueError, match="same number"):
        detailed_classification_metrics(["positive"], [])
    with pytest.raises(ValueError, match="configured classes"):
        detailed_classification_metrics(["mixed"], ["positive"])


def test_model_comparison_reports_metrics_without_test_set_selection():
    reports = {
        "NB": detailed_classification_metrics(
            ["positive", "neutral", "negative"],
            ["positive", "positive", "positive"],
        ),
        "LR": detailed_classification_metrics(
            ["positive", "neutral", "negative"],
            ["positive", "neutral", "negative"],
        ),
    }

    comparison = compare_classification_reports(reports)

    assert comparison["selection_metric"] is None
    assert "training-only cross-validation" in comparison["selection_reason"]
    assert (
        comparison["metrics"]["LR"]["macro_f1"]
        > comparison["metrics"]["NB"]["macro_f1"]
    )
    assert set(comparison["metrics"]["LR"]) == {
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    }


def test_cross_validation_runs_all_scorers_and_rejects_insufficient_classes():
    texts = []
    labels = []
    for label, terms in (
        ("negative", ("poor fit", "terrible fabric")),
        ("neutral", ("average fit", "standard fabric")),
        ("positive", ("great fit", "beautiful fabric")),
    ):
        for index in range(10):
            texts.append(f"{terms[index % 2]} item{index}")
            labels.append(label)

    result = cross_validate_pipelines(
        {"Naive Bayes": create_naive_bayes_pipeline()},
        texts,
        labels,
        folds=5,
    )

    metrics = result["models"]["Naive Bayes"]["metrics"]
    assert result["metrics_scope"] == "training partition only"
    assert len(metrics["accuracy"]["fold_scores"]) == 5
    assert metrics["f1_macro"]["mean"] >= 0
    assert metrics["f1_macro"]["standard_deviation"] >= 0
    with pytest.raises(ValueError, match="at least 5 training rows"):
        cross_validate_pipelines(
            {"Naive Bayes": create_naive_bayes_pipeline()},
            ["one", "two", "three"],
            ["negative", "neutral", "positive"],
            folds=5,
        )


def test_error_extraction_includes_required_review_context_and_probabilities():
    errors = extract_misclassifications(
        ["neutral", "positive", "negative"],
        ["positive", "positive", "neutral"],
        ["mixed review", "correct", "dissatisfied review"],
        [11, 12, 13],
        ratings=[3, 5, 1],
        probabilities=np.array(
            [
                [0.1, 0.2, 0.7],
                [0.05, 0.05, 0.9],
                [0.2, 0.6, 0.2],
            ]
        ),
    )

    assert errors["error_category"].tolist() == [
        "neutral_as_positive",
        "negative_as_neutral",
    ]
    assert errors["review_text"].tolist() == [
        "mixed review",
        "dissatisfied review",
    ]
    assert errors["rating"].tolist() == [3, 1]
    assert errors["predicted_class_probability"].tolist() == [0.7, 0.6]


def test_error_extraction_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="must align"):
        extract_misclassifications(
            ["positive"],
            ["negative"],
            ["review"],
            [1, 2],
        )
    with pytest.raises(ValueError, match="Probability dimensions"):
        extract_misclassifications(
            ["positive"],
            ["negative"],
            ["review"],
            [1],
            probabilities=np.zeros((1, 2)),
        )


def test_confidence_summary_includes_neutral_errors_and_threshold_counts():
    result = summarize_prediction_confidence(
        ["neutral", "positive", "negative", "neutral"],
        ["positive", "positive", "negative", "negative"],
        np.array(
            [
                [0.05, 0.10, 0.85],
                [0.02, 0.08, 0.90],
                [0.80, 0.10, 0.10],
                [0.45, 0.30, 0.25],
            ]
        ),
    )

    assert result["incorrect_predictions"]["count"] == 2
    assert result["incorrect_neutral_reviews"]["count"] == 2
    assert result["incorrect_neutral_reviews"]["high_confidence_count"] == 1
    assert result["probabilities_are_calibrated"] is False
    with pytest.raises(ValueError, match="must satisfy"):
        summarize_prediction_confidence(
            ["positive"],
            ["positive"],
            np.array([[0.1, 0.2, 0.7]]),
            high_threshold=0.4,
            low_threshold=0.5,
        )


def test_split_verification_detects_mismatch():
    metadata = {
        "training_samples": 8,
        "testing_samples": 2,
        "text_column": "text_normalized",
        "target_column": "sentiment",
    }
    verify_reconstructed_split(8, 2, metadata, "text_normalized", "sentiment")
    with pytest.raises(ValueError, match="does not match"):
        verify_reconstructed_split(7, 3, metadata, "text_normalized", "sentiment")


def test_reports_and_evaluation_visualizations_are_saved(tmp_path):
    reports = {
        "Naive Bayes": detailed_classification_metrics(
            ["positive", "neutral", "negative"],
            ["positive", "positive", "negative"],
        ),
        "Logistic Regression": detailed_classification_metrics(
            ["positive", "neutral", "negative"],
            ["positive", "neutral", "negative"],
        ),
    }
    comparison = compare_classification_reports(reports)
    cv = {
        name: {
            "metrics": {
                metric: {"mean": 0.6, "standard_deviation": 0.1}
                for metric in ("accuracy", "f1_macro", "f1_weighted")
            }
        }
        for name in reports
    }
    confidence = {
        name: {
            key: {"mean_confidence": value}
            for key, value in (
                ("correct_predictions", 0.8),
                ("incorrect_predictions", 0.6),
                ("incorrect_neutral_reviews", 0.7),
            )
        }
        for name in reports
    }
    report_path = save_metrics_json(
        {"comparison": comparison}, tmp_path / "reports" / "evaluation.json"
    )
    figure_paths = [
        plot_confusion_matrices(
            {"Naive Bayes": reports["Naive Bayes"]["confusion_matrix"]},
            tmp_path / "confusion.png",
        ),
        plot_model_comparison(comparison["metrics"], tmp_path / "performance.png"),
        plot_per_class_f1(reports, tmp_path / "per_class_f1.png"),
        plot_class_distribution(
            {"negative": 2, "neutral": 3, "positive": 5},
            tmp_path / "class_distribution.png",
        ),
        plot_cross_validation(cv, tmp_path / "cross_validation.png"),
        plot_confidence_comparison(confidence, tmp_path / "confidence.png"),
    ]

    assert json.loads(report_path.read_text(encoding="utf-8"))["comparison"][
        "selection_metric"
    ] is None
    assert all(path.is_file() and path.stat().st_size > 0 for path in figure_paths)
