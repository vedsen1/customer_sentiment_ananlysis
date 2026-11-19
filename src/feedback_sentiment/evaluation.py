"""Shared classification metrics and plots for lexicon, model, and later phases."""

import json
import warnings
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from feedback_sentiment.config import RATING_COLUMN, SENTIMENT_LABELS


def evaluate_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = SENTIMENT_LABELS,
) -> dict[str, Any]:
    """Return aggregate, per-class, and oriented confusion-matrix metrics."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(labels))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=list(labels),
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=list(labels),
                average="weighted",
                zero_division=0,
            )
        ),
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
        "confusion_matrix": matrix.astype(int).tolist(),
        "n_samples": int(len(y_true)),
    }


def detailed_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = SENTIMENT_LABELS,
) -> dict[str, Any]:
    """Return a full classification report and consistently ordered matrix."""
    if len(y_true) == 0:
        raise ValueError("Classification metrics require at least one sample")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same number of samples")
    if not labels:
        raise ValueError("At least one class label is required")
    if not set(y_true).issubset(labels) or not set(y_pred).issubset(labels):
        raise ValueError("Labels and predictions must belong to the configured classes")

    report = classification_report(
        y_true,
        y_pred,
        labels=list(labels),
        output_dict=True,
        zero_division=0,
    )
    return {
        "labels": list(labels),
        "classification_report": _json_safe(report),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(labels)
        ).astype(int).tolist(),
    }


def compare_classification_reports(
    reports_by_model: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize test-set metrics without selecting a model from test results."""
    if not reports_by_model:
        raise ValueError("At least one classification report is required")
    comparison: dict[str, dict[str, float]] = {}
    for model_name, report_data in reports_by_model.items():
        report = report_data["classification_report"]
        comparison[model_name] = {
            "accuracy": float(report["accuracy"]),
            "macro_precision": float(report["macro avg"]["precision"]),
            "macro_recall": float(report["macro avg"]["recall"]),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "weighted_precision": float(report["weighted avg"]["precision"]),
            "weighted_recall": float(report["weighted avg"]["recall"]),
            "weighted_f1": float(report["weighted avg"]["f1-score"]),
        }
    return {
        "metrics": comparison,
        "selection_metric": None,
        "selection_reason": (
            "The held-out test set is for final evaluation only. Model selection "
            "is based on training-only cross-validation."
        ),
    }


def compare_agreement(
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    labels: Sequence[str] = SENTIMENT_LABELS,
) -> dict[str, Any]:
    """Summarize prediction agreement, Cohen's kappa, and a label crosstab."""
    table = pd.crosstab(
        pd.Series(pred_a, name="method_a"),
        pd.Series(pred_b, name="method_b"),
    ).reindex(index=labels, columns=labels, fill_value=0)
    return {
        "agreement_rate": float(np.mean(np.asarray(pred_a) == np.asarray(pred_b))),
        "cohens_kappa": float(
            cohen_kappa_score(pred_a, pred_b, labels=list(labels))
        ),
        "crosstab": {
            row_label: {
                column_label: int(table.loc[row_label, column_label])
                for column_label in labels
            }
            for row_label in labels
        },
    }


def extract_misclassifications(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    review_texts: Sequence[str],
    review_ids: Sequence[Any],
    ratings: Sequence[Any] | None = None,
    probabilities: np.ndarray | None = None,
    probability_labels: Sequence[str] = SENTIMENT_LABELS,
) -> pd.DataFrame:
    """Build a row-aligned table of errors, optional scores, and review context."""
    lengths = [len(y_true), len(y_pred), len(review_texts), len(review_ids)]
    if len(set(lengths)) != 1:
        raise ValueError("Labels, predictions, review texts, and IDs must align")
    if ratings is not None and len(ratings) != lengths[0]:
        raise ValueError("Ratings must align with the evaluation samples")
    if probabilities is not None and probabilities.shape != (
        lengths[0],
        len(probability_labels),
    ):
        raise ValueError("Probability dimensions do not align with samples and labels")
    if probabilities is not None and not (
        set(y_true).union(y_pred).issubset(probability_labels)
    ):
        raise ValueError("Probability labels must include all actual and predicted labels")

    records = []
    probability_label_list = list(probability_labels)
    for index, (actual, predicted) in enumerate(zip(y_true, y_pred)):
        if actual == predicted:
            continue
        record: dict[str, Any] = {
            "review_id": review_ids[index],
            "actual_sentiment": actual,
            "predicted_sentiment": predicted,
            "review_text": review_texts[index],
            "error_category": f"{actual}_as_{predicted}",
        }
        if ratings is not None:
            record["rating"] = ratings[index]
        if probabilities is not None:
            predicted_index = probability_label_list.index(predicted)
            actual_index = probability_label_list.index(actual)
            record["predicted_class_probability"] = float(
                probabilities[index, predicted_index]
            )
            record["actual_class_probability"] = float(
                probabilities[index, actual_index]
            )
            record["max_probability"] = float(np.max(probabilities[index]))
        records.append(record)
    return pd.DataFrame.from_records(records)


def summarize_prediction_confidence(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    probabilities: np.ndarray,
    probability_labels: Sequence[str] = SENTIMENT_LABELS,
    high_threshold: float = 0.8,
    low_threshold: float = 0.55,
) -> dict[str, Any]:
    """Summarize confidence for correct, incorrect, and neutral predictions."""
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("Confidence analysis requires aligned non-empty labels")
    if probabilities.shape != (len(y_true), len(probability_labels)):
        raise ValueError("Probability dimensions do not align with labels")
    if not 0 <= low_threshold <= high_threshold <= 1:
        raise ValueError("Confidence thresholds must satisfy 0 <= low <= high <= 1")
    probability_label_list = list(probability_labels)
    if not set(y_pred).issubset(probability_label_list):
        raise ValueError("Probability labels must include all predicted labels")

    predicted_indices = np.asarray(
        [probability_label_list.index(label) for label in y_pred],
        dtype=int,
    )
    confidence = probabilities[np.arange(len(y_pred)), predicted_indices]
    correct = np.asarray(y_true) == np.asarray(y_pred)
    actual = np.asarray(y_true)
    incorrect_neutral = (~correct) & (actual == "neutral")

    def group_summary(mask: np.ndarray) -> dict[str, Any]:
        selected = confidence[mask]
        return {
            "count": int(selected.size),
            "mean_confidence": float(selected.mean()) if selected.size else None,
            "median_confidence": float(np.median(selected)) if selected.size else None,
            "high_confidence_count": int((selected >= high_threshold).sum()),
            "low_confidence_count": int((selected <= low_threshold).sum()),
        }

    return {
        "confidence_definition": "probability assigned to the predicted class",
        "high_threshold": high_threshold,
        "low_threshold": low_threshold,
        "probabilities_are_calibrated": False,
        "all_predictions": group_summary(np.ones(len(y_true), dtype=bool)),
        "correct_predictions": group_summary(correct),
        "incorrect_predictions": group_summary(~correct),
        "incorrect_neutral_reviews": group_summary(incorrect_neutral),
        "note": (
            "Predicted probabilities express model scores and are not guaranteed "
            "to be calibrated probabilities."
        ),
    }


def cross_validate_pipelines(
    pipelines: dict[str, Any],
    texts: Sequence[str],
    labels: Sequence[str],
    folds: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Cross-validate complete pipelines on training rows using shared folds."""
    if not pipelines:
        raise ValueError("At least one model pipeline is required")
    if len(texts) == 0 or len(texts) != len(labels):
        raise ValueError("Cross-validation requires aligned non-empty texts and labels")
    if folds < 2:
        raise ValueError("At least two cross-validation folds are required")
    class_counts = pd.Series(labels).value_counts()
    if class_counts.min() < folds:
        raise ValueError(
            f"Each class needs at least {folds} training rows for stratified folds"
        )

    scoring = {
        "accuracy": "accuracy",
        "precision_macro": make_scorer(
            precision_score, average="macro", zero_division=0
        ),
        "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
        "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
        "precision_weighted": make_scorer(
            precision_score, average="weighted", zero_division=0
        ),
        "recall_weighted": make_scorer(
            recall_score, average="weighted", zero_division=0
        ),
        "f1_weighted": make_scorer(f1_score, average="weighted", zero_division=0),
    }
    splitter = StratifiedKFold(
        n_splits=folds, shuffle=True, random_state=random_state
    )
    results: dict[str, Any] = {
        "folds": folds,
        "random_state": random_state,
        "training_samples": int(len(texts)),
        "metrics_scope": "training partition only",
        "models": {},
    }
    for model_name, pipeline in pipelines.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scores = cross_validate(
                pipeline,
                texts,
                labels,
                cv=splitter,
                scoring=scoring,
                return_train_score=False,
                n_jobs=1,
                error_score="raise",
            )
        metric_results = {}
        for metric_name in scoring:
            fold_scores = scores[f"test_{metric_name}"]
            metric_results[metric_name] = {
                "mean": float(np.mean(fold_scores)),
                "standard_deviation": float(np.std(fold_scores, ddof=1)),
                "fold_scores": [float(score) for score in fold_scores],
            }
        results["models"][model_name] = {
            "metrics": metric_results,
            "warnings": [str(warning.message) for warning in caught],
        }
    return results


def verify_reconstructed_split(
    train_count: int,
    test_count: int,
    metadata: dict[str, Any],
    text_column: str,
    target_column: str,
) -> None:
    """Fail if the deterministic split does not match the recorded training run."""
    expected = {
        "training_samples": train_count,
        "testing_samples": test_count,
        "text_column": text_column,
        "target_column": target_column,
    }
    mismatches = [
        f"{key}: expected {metadata.get(key)!r}, reconstructed {value!r}"
        for key, value in expected.items()
        if metadata.get(key) != value
    ]
    if mismatches:
        raise ValueError(
            "Reconstructed split does not match Phase 5 training metadata: "
            + "; ".join(mismatches)
        )


def plot_confusion_matrices(
    matrices_by_name: dict[str, Sequence[Sequence[int]]],
    output_path: Path,
    labels: Sequence[str] = SENTIMENT_LABELS,
) -> Path:
    """Save row-normalized heatmaps annotated with counts and percentages."""
    names = list(matrices_by_name)
    fig, axes = plt.subplots(
        1, len(names), figsize=(6 * len(names), 5), squeeze=False
    )
    for ax, name in zip(axes[0], names):
        counts = np.asarray(matrices_by_name[name], dtype=int)
        row_totals = counts.sum(axis=1, keepdims=True)
        percentages = np.divide(
            counts * 100,
            row_totals,
            out=np.zeros_like(counts, dtype=float),
            where=row_totals != 0,
        )
        annotations = np.empty(counts.shape, dtype=object)
        for row in range(counts.shape[0]):
            for column in range(counts.shape[1]):
                annotations[row, column] = (
                    f"{counts[row, column]}\n{percentages[row, column]:.1f}%"
                )
        sns.heatmap(
            percentages,
            annot=annotations,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            xticklabels=labels,
            yticklabels=labels,
            cbar=True,
            ax=ax,
        )
        ax.set(title=name, xlabel="Predicted label", ylabel="Actual sentiment")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_metric_comparison(
    metrics_by_name: dict[str, dict[str, Any]], output_path: Path
) -> Path:
    """Save grouped bars for accuracy, macro-F1, and class-wise F1."""
    metric_names = ["accuracy", "macro_f1"] + [
        f"f1_{label}" for label in SENTIMENT_LABELS
    ]
    method_names = list(metrics_by_name)
    x = np.arange(len(metric_names))
    width = 0.8 / max(len(method_names), 1)
    fig, ax = plt.subplots(figsize=(max(9, len(metric_names) * 1.6), 5))
    for index, method in enumerate(method_names):
        metrics = metrics_by_name[method]
        values = [metrics["accuracy"], metrics["macro_f1"]]
        values.extend(
            metrics["per_class"][label]["f1"] for label in SENTIMENT_LABELS
        )
        positions = x - 0.4 + width / 2 + index * width
        bars = ax.bar(positions, values, width, label=method)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set(
        title="Classification Metric Comparison",
        xlabel="Metric",
        ylabel="Score",
        xticks=x,
        xticklabels=metric_names,
        ylim=(0, 1.15),
    )
    ax.legend(title="Method")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_scores_by_rating(
    df: pd.DataFrame, score_columns: dict[str, str], output_path: Path
) -> Path:
    """Save one score-distribution boxplot panel per method across star ratings."""
    names = list(score_columns)
    fig, axes = plt.subplots(
        1, len(names), figsize=(5 * len(names), 5), squeeze=False
    )
    for ax, title in zip(axes[0], names):
        sns.boxplot(data=df, x=RATING_COLUMN, y=score_columns[title], ax=ax)
        ax.set(
            title=title,
            xlabel="Rating (stars)",
            ylabel="Polarity score",
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _json_safe(value: Any) -> Any:
    """Convert nested NumPy and pandas values to standard JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def save_metrics_json(metrics: dict[str, Any], path: Path) -> Path:
    """Write nested metrics as indented JSON after converting NumPy values."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(_json_safe(metrics), metrics_file, indent=2, ensure_ascii=True)
        metrics_file.write("\n")
    return output_path


def plot_model_comparison(
    metrics_by_model: dict[str, dict[str, float]],
    output_path: Path,
) -> Path:
    """Plot aggregate held-out accuracy and macro/weighted F1 for each model."""
    metric_names = ("accuracy", "macro_f1", "weighted_f1")
    models = list(metrics_by_model)
    positions = np.arange(len(metric_names))
    width = 0.8 / len(models)
    figure, axis = plt.subplots(figsize=(8, 5))
    for model_index, model_name in enumerate(models):
        values = [metrics_by_model[model_name][key] for key in metric_names]
        offset = -0.4 + width / 2 + model_index * width
        bars = axis.bar(positions + offset, values, width, label=model_name)
        axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    axis.set(
        title="Held-out Model Performance",
        ylabel="Score",
        ylim=(0, 1.12),
        xticks=positions,
        xticklabels=("Accuracy", "Macro F1", "Weighted F1"),
    )
    axis.legend()
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_per_class_f1(
    reports_by_model: dict[str, dict[str, Any]],
    output_path: Path,
    labels: Sequence[str] = SENTIMENT_LABELS,
) -> Path:
    """Plot per-class F1 scores from machine-readable classification reports."""
    models = list(reports_by_model)
    positions = np.arange(len(labels))
    width = 0.8 / len(models)
    figure, axis = plt.subplots(figsize=(8, 5))
    for model_index, model_name in enumerate(models):
        report = reports_by_model[model_name]["classification_report"]
        values = [report[label]["f1-score"] for label in labels]
        offset = -0.4 + width / 2 + model_index * width
        bars = axis.bar(positions + offset, values, width, label=model_name)
        axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    axis.set(
        title="Per-class F1 on the Held-out Test Set",
        ylabel="F1-score",
        ylim=(0, 1.12),
        xticks=positions,
        xticklabels=labels,
        xlabel="Actual sentiment class",
    )
    axis.legend()
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_class_distribution(
    counts_by_class: dict[str, int],
    output_path: Path,
) -> Path:
    """Plot absolute counts and label each class bar with its percentage."""
    labels = list(counts_by_class)
    counts = [counts_by_class[label] for label in labels]
    total = sum(counts)
    percentages = [count / total * 100 if total else 0 for count in counts]
    figure, axis = plt.subplots(figsize=(7, 5))
    bars = axis.bar(labels, counts, color=["#d62728", "#7f7f7f", "#2ca02c"])
    axis.bar_label(
        bars,
        labels=[
            f"{count:,}\n({percentage:.1f}%)"
            for count, percentage in zip(counts, percentages)
        ],
        padding=3,
    )
    axis.set(
        title="Sentiment Label Distribution",
        xlabel="Sentiment class",
        ylabel="Number of reviews",
        ylim=(0, max(counts, default=0) * 1.18),
    )
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_cross_validation(
    cross_validation_by_model: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot fold-mean accuracy, macro F1, and weighted F1 with standard deviation."""
    metrics = ("accuracy", "f1_macro", "f1_weighted")
    labels = ("Accuracy", "Macro F1", "Weighted F1")
    models = list(cross_validation_by_model)
    positions = np.arange(len(metrics))
    width = 0.8 / len(models)
    figure, axis = plt.subplots(figsize=(9, 5))
    for model_index, model_name in enumerate(models):
        model_results = cross_validation_by_model[model_name]["metrics"]
        means = [model_results[key]["mean"] for key in metrics]
        deviations = [
            model_results[key]["standard_deviation"] for key in metrics
        ]
        offset = -0.4 + width / 2 + model_index * width
        axis.bar(
            positions + offset,
            means,
            width,
            yerr=deviations,
            capsize=4,
            label=model_name,
        )
    axis.set(
        title="Training-set Stratified Cross-validation",
        ylabel="Score (mean +/- standard deviation)",
        ylim=(0, 1),
        xticks=positions,
        xticklabels=labels,
    )
    axis.legend()
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_confidence_comparison(
    confidence_by_model: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Compare mean predicted-class confidence for correct and incorrect rows."""
    model_names = list(confidence_by_model)
    categories = (
        "correct_predictions",
        "incorrect_predictions",
        "incorrect_neutral_reviews",
    )
    category_labels = ("Correct", "Incorrect", "Incorrect neutral")
    positions = np.arange(len(categories))
    width = 0.8 / len(model_names)
    figure, axis = plt.subplots(figsize=(9, 5))
    for model_index, model_name in enumerate(model_names):
        values = []
        for category in categories:
            mean_value = confidence_by_model[model_name][category][
                "mean_confidence"
            ]
            values.append(0.0 if mean_value is None else mean_value)
        offset = -0.4 + width / 2 + model_index * width
        axis.bar(positions + offset, values, width, label=model_name)
    axis.set(
        title="Mean Probability Assigned to Predicted Class",
        ylabel="Mean predicted-class probability",
        ylim=(0, 1),
        xticks=positions,
        xticklabels=category_labels,
    )
    axis.legend()
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output_path
