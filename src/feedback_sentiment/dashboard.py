"""Reusable dashboard helpers for saved sentiment models and report artifacts."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from feedback_sentiment.config import (
    CLASS_DISTRIBUTION_REPORT_PATH,
    CONFIDENCE_ANALYSIS_REPORT_PATH,
    CROSS_VALIDATION_REPORT_PATH,
    EVALUATION_CONFUSION_FIGURES,
    LOGISTIC_REGRESSION_CLASSIFICATION_REPORT_PATH,
    LOGISTIC_REGRESSION_PIPELINE_PATH,
    MODEL_COMPARISON_REPORT_PATH,
    MODEL_PERFORMANCE_FIGURE_PATH,
    NAIVE_BAYES_CLASSIFICATION_REPORT_PATH,
    NAIVE_BAYES_PIPELINE_PATH,
    PER_CLASS_F1_FIGURE_PATH,
    CLASS_DISTRIBUTION_FIGURE_PATH,
    CROSS_VALIDATION_FIGURE_PATH,
    CONFIDENCE_FIGURE_PATH,
)
from feedback_sentiment.data_loader import load_preprocessed_reviews
from feedback_sentiment.models import load_model_pipeline
from feedback_sentiment.preprocessing import light_clean_text, normalize_text


DASHBOARD_MODEL_PIPELINES = {
    "Logistic Regression": LOGISTIC_REGRESSION_PIPELINE_PATH,
    "Multinomial Naive Bayes": NAIVE_BAYES_PIPELINE_PATH,
}

DASHBOARD_REPORTS = {
    "model_comparison": MODEL_COMPARISON_REPORT_PATH,
    "logistic_regression": LOGISTIC_REGRESSION_CLASSIFICATION_REPORT_PATH,
    "naive_bayes": NAIVE_BAYES_CLASSIFICATION_REPORT_PATH,
    "cross_validation": CROSS_VALIDATION_REPORT_PATH,
    "class_distribution": CLASS_DISTRIBUTION_REPORT_PATH,
    "confidence_analysis": CONFIDENCE_ANALYSIS_REPORT_PATH,
}

DASHBOARD_FIGURES = {
    "naive_bayes_confusion_matrix": EVALUATION_CONFUSION_FIGURES[
        "Multinomial Naive Bayes"
    ],
    "logistic_regression_confusion_matrix": EVALUATION_CONFUSION_FIGURES[
        "Logistic Regression"
    ],
    "model_performance": MODEL_PERFORMANCE_FIGURE_PATH,
    "per_class_f1": PER_CLASS_F1_FIGURE_PATH,
    "class_distribution": CLASS_DISTRIBUTION_FIGURE_PATH,
    "cross_validation": CROSS_VALIDATION_FIGURE_PATH,
    "confidence": CONFIDENCE_FIGURE_PATH,
}


def load_dashboard_pipeline(model_name: str) -> Pipeline:
    """Load a configured fitted pipeline, reporting a useful missing-file error."""
    if model_name not in DASHBOARD_MODEL_PIPELINES:
        raise ValueError(f"Unknown sentiment model: {model_name}")
    path = DASHBOARD_MODEL_PIPELINES[model_name]
    if not path.is_file():
        raise FileNotFoundError(
            f"The saved {model_name} pipeline was not found at {path}. "
            r"Create the Phase 5 artifacts with scripts\train_models.py first."
        )
    return load_model_pipeline(path)


def load_dashboard_dataset() -> pd.DataFrame:
    """Load the existing preprocessed review dataset without changing it."""
    return load_preprocessed_reviews()


def load_dashboard_json(path: Path) -> dict[str, Any]:
    """Read a Phase 6 JSON report and validate its top-level structure."""
    report_path = Path(path)
    if not report_path.is_file():
        raise FileNotFoundError(
            f"Required evaluation report was not found at {report_path}. "
            r"Run scripts\evaluate_models.py to generate Phase 6 reports."
        )
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Evaluation report at {report_path} is not valid JSON."
        ) from error
    if not isinstance(report, dict):
        raise ValueError(
            f"Evaluation report at {report_path} must contain a JSON object."
        )
    return report


def load_dashboard_figure(path: Path) -> bytes:
    """Read a saved Phase 6 figure, with an explicit missing-artifact error."""
    figure_path = Path(path)
    if not figure_path.is_file():
        raise FileNotFoundError(
            f"Evaluation figure was not found at {figure_path}. "
            r"Run scripts\evaluate_models.py to generate Phase 6 figures."
        )
    return figure_path.read_bytes()


def preprocess_review_text(review: object) -> str | None:
    """Apply the existing light-cleaning and normalization stages to one review."""
    if not isinstance(review, str) or not review.strip():
        return None
    light_text = light_clean_text(review)
    if not light_text:
        return None
    return normalize_text(light_text)


def predict_single_review(pipeline: Pipeline, review: str) -> dict[str, Any]:
    """Predict one raw review and include class probabilities when supported."""
    model_text = preprocess_review_text(review)
    if model_text is None:
        raise ValueError("Prediction requires a non-empty review.")
    prediction = str(pipeline.predict([model_text])[0])
    probability_method = getattr(pipeline, "predict_proba", None)
    probabilities = None
    if callable(probability_method):
        classifier = pipeline.named_steps.get("classifier")
        classes = getattr(classifier, "classes_", None)
        if classes is None:
            raise ValueError(
                "The saved model supports probabilities but does not expose "
                "its fitted class labels."
            )
        scores = probability_method([model_text])[0]
        probabilities = {
            str(label): float(score) for label, score in zip(classes, scores)
        }
    return {"sentiment": prediction, "probabilities": probabilities}


def _unused_column_name(existing: set[object], preferred: str) -> str:
    """Choose an output name without replacing a user's uploaded column."""
    if preferred not in existing:
        return preferred
    suffix = 1
    while f"{preferred} ({suffix})" in existing:
        suffix += 1
    return f"{preferred} ({suffix})"


def predict_uploaded_reviews(
    uploaded: pd.DataFrame,
    text_column: str,
    pipeline: Pipeline,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add predictions while preserving all uploaded columns and row order."""
    if not isinstance(uploaded, pd.DataFrame):
        raise ValueError("Uploaded CSV content must be a pandas DataFrame.")
    if uploaded.empty:
        raise ValueError("The uploaded CSV must contain at least one row.")
    if text_column not in uploaded.columns:
        raise ValueError(f"Selected review column {text_column!r} does not exist.")

    results = uploaded.copy(deep=True)
    original_columns = set(results.columns)
    prediction_column = _unused_column_name(
        original_columns, "Predicted sentiment"
    )
    status_column = _unused_column_name(
        original_columns | {prediction_column}, "Prediction status"
    )
    normalized_texts: list[str] = []
    valid_positions: list[int] = []
    predictions = ["Not predicted"] * len(results)
    statuses = ["Skipped: review must be non-empty text"] * len(results)

    for position, review in enumerate(results[text_column].tolist()):
        normalized = preprocess_review_text(review)
        if normalized is not None:
            normalized_texts.append(normalized)
            valid_positions.append(position)

    if normalized_texts:
        model_predictions = pipeline.predict(normalized_texts)
        for position, label in zip(valid_positions, model_predictions):
            predictions[position] = str(label)
            statuses[position] = "Predicted"

    results[prediction_column] = predictions
    results[status_column] = statuses
    return results, {
        "prediction_column": prediction_column,
        "status_column": status_column,
        "valid_rows": len(valid_positions),
        "invalid_rows": len(results) - len(valid_positions),
    }
