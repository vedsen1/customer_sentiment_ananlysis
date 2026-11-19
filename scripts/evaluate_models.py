"""Evaluate saved sentiment pipelines on the Phase 5 split."""

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.stdout.reconfigure(encoding="ascii", errors="replace")

from feedback_sentiment.config import (
    CLASS_DISTRIBUTION_FIGURE_PATH,
    CLASS_DISTRIBUTION_REPORT_PATH,
    CONFIDENCE_ANALYSIS_REPORT_PATH,
    CONFIDENCE_FIGURE_PATH,
    CROSS_VALIDATION_FIGURE_PATH,
    CROSS_VALIDATION_FOLDS,
    CROSS_VALIDATION_REPORT_PATH,
    EVALUATION_CONFUSION_FIGURES,
    HIGH_CONFIDENCE_THRESHOLD,
    LABEL_COLUMN,
    LOGISTIC_REGRESSION_ERRORS_PATH,
    LOGISTIC_REGRESSION_CLASSIFICATION_REPORT_PATH,
    LOGISTIC_REGRESSION_PIPELINE_PATH,
    MODEL_COMPARISON_REPORT_PATH,
    MODEL_PERFORMANCE_FIGURE_PATH,
    MODEL_TEXT_COLUMN,
    MODEL_TRAINING_METADATA_PATH,
    NAIVE_BAYES_ERRORS_PATH,
    NAIVE_BAYES_CLASSIFICATION_REPORT_PATH,
    NAIVE_BAYES_PIPELINE_PATH,
    PER_CLASS_F1_FIGURE_PATH,
    LOW_CONFIDENCE_THRESHOLD,
    RATING_COLUMN,
    REVIEW_ID_COLUMN,
    SENTIMENT_LABELS,
    TEXT_COLUMN,
)
from feedback_sentiment.data_loader import load_preprocessed_reviews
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
    load_model_pipeline,
    predict_sentiment,
    prepare_model_split,
    tfidf_configuration,
)


MODEL_SPECS = {
    "Multinomial Naive Bayes": {
        "path": NAIVE_BAYES_PIPELINE_PATH,
        "error_path": NAIVE_BAYES_ERRORS_PATH,
        "report_path": NAIVE_BAYES_CLASSIFICATION_REPORT_PATH,
    },
    "Logistic Regression": {
        "path": LOGISTIC_REGRESSION_PIPELINE_PATH,
        "error_path": LOGISTIC_REGRESSION_ERRORS_PATH,
        "report_path": LOGISTIC_REGRESSION_CLASSIFICATION_REPORT_PATH,
    },
}


def _validate_training_metadata(metadata: dict[str, Any]) -> None:
    """Confirm required split and representation settings match this project."""
    required = (
        "training_samples",
        "testing_samples",
        "test_size",
        "random_state",
        "text_column",
        "target_column",
        "tfidf_configuration",
        "models",
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(
            "Phase 5 metadata cannot reproduce the original split; missing: "
            + ", ".join(missing)
        )
    if metadata["test_size"] != 0.2 or metadata["random_state"] != 42:
        raise ValueError("Phase 5 split settings differ from the current project")
    if metadata["text_column"] != MODEL_TEXT_COLUMN:
        raise ValueError("Phase 5 used a different text representation")
    if metadata["target_column"] != LABEL_COLUMN:
        raise ValueError("Phase 5 used a different target column")
    if metadata["tfidf_configuration"] != tfidf_configuration():
        raise ValueError("Phase 5 TF-IDF configuration does not match project config")


def _validate_pipeline(
    model_name: str,
    pipeline,
    metadata: dict[str, Any],
) -> None:
    """Check a saved Phase 5 pipeline matches recorded model configuration."""
    if not hasattr(pipeline, "named_steps") or not {
        "tfidf",
        "classifier",
    }.issubset(pipeline.named_steps):
        raise ValueError(f"{model_name} artifact is not a TF-IDF classifier pipeline")
    vectorizer = pipeline.named_steps["tfidf"]
    expected_tfidf = metadata["tfidf_configuration"]
    actual_tfidf = {
        "max_features": vectorizer.max_features,
        "min_df": vectorizer.min_df,
        "max_df": vectorizer.max_df,
        "ngram_range": list(vectorizer.ngram_range),
        "sublinear_tf": vectorizer.sublinear_tf,
        "stop_words": vectorizer.stop_words,
    }
    if actual_tfidf != expected_tfidf:
        raise ValueError(f"{model_name} pipeline TF-IDF settings differ from metadata")
    classifier_classes = set(pipeline.named_steps["classifier"].classes_)
    if classifier_classes != set(SENTIMENT_LABELS):
        raise ValueError(f"{model_name} pipeline has unexpected fitted classes")
    classifier = pipeline.named_steps["classifier"]
    expected_classifier = metadata["models"][model_name][
        "classifier_configuration"
    ]
    actual_classifier = (
        {"alpha": classifier.alpha}
        if model_name == "Multinomial Naive Bayes"
        else {
            "max_iter": classifier.max_iter,
            "random_state": classifier.random_state,
        }
    )
    if actual_classifier != expected_classifier:
        raise ValueError(
            f"{model_name} classifier settings differ from Phase 5 metadata"
        )


def _error_summary(errors: pd.DataFrame) -> dict[str, Any]:
    """Summarize confusion directions and review lengths without claiming causes."""
    counts = {
        f"{actual}_as_{predicted}": int(
            errors["error_category"].eq(f"{actual}_as_{predicted}").sum()
        )
        for actual, predicted in (
            ("neutral", "positive"),
            ("neutral", "negative"),
            ("positive", "negative"),
            ("positive", "neutral"),
            ("negative", "positive"),
            ("negative", "neutral"),
        )
    }
    if errors.empty:
        return {"error_count": 0, "required_error_directions": counts, "examples": []}

    error_lengths = errors["review_text"].fillna("").map(
        lambda text: len(str(text).split())
    )
    examples = []
    for category in counts:
        matching = errors.loc[errors["error_category"].eq(category)]
        if matching.empty:
            continue
        matching = matching.sort_values(
            "max_probability", ascending=False, kind="stable"
        ).head(2)
        for _, row in matching.iterrows():
            examples.append(
                {
                    "error_category": category,
                    "review_id": int(row["review_id"]),
                    "rating": (
                        int(row["rating"]) if pd.notna(row["rating"]) else None
                    ),
                    "predicted_class_probability": float(
                        row["predicted_class_probability"]
                    ),
                    "review_excerpt": str(row["review_text"])[:350],
                }
            )
    return {
        "error_count": int(len(errors)),
        "required_error_directions": counts,
        "mean_review_word_count": float(error_lengths.mean()),
        "median_review_word_count": float(error_lengths.median()),
        "examples": examples,
    }


def _class_distribution(dataset: pd.DataFrame) -> dict[str, Any]:
    """Report counts and percentages in the stable configured label order."""
    counts = dataset[LABEL_COLUMN].value_counts().reindex(
        SENTIMENT_LABELS, fill_value=0
    )
    total = int(counts.sum())
    return {
        "total_samples": total,
        "counts": {label: int(counts[label]) for label in SENTIMENT_LABELS},
        "percentages": {
            label: float(counts[label] / total * 100) if total else 0.0
            for label in SENTIMENT_LABELS
        },
        "imbalance_ratio_largest_to_smallest": (
            float(counts.max() / counts[counts > 0].min())
            if (counts > 0).any()
            else None
        ),
    }


def main() -> None:
    """Evaluate existing fitted models, cross-validate train only, and save reports."""
    dataset = load_preprocessed_reviews()
    required_columns = (
        MODEL_TEXT_COLUMN,
        LABEL_COLUMN,
        TEXT_COLUMN,
        REVIEW_ID_COLUMN,
        RATING_COLUMN,
    )
    missing_columns = [column for column in required_columns if column not in dataset]
    if missing_columns:
        raise ValueError(
            "Preprocessed dataset is missing evaluation columns: "
            + ", ".join(missing_columns)
        )
    metadata = json.loads(
        MODEL_TRAINING_METADATA_PATH.read_text(encoding="utf-8")
    )
    _validate_training_metadata(metadata)

    train_text, test_text, train_labels, test_labels = prepare_model_split(
        dataset,
        text_column=MODEL_TEXT_COLUMN,
        target_column=LABEL_COLUMN,
        test_size=metadata["test_size"],
        random_state=metadata["random_state"],
    )
    verify_reconstructed_split(
        len(train_text),
        len(test_text),
        metadata,
        MODEL_TEXT_COLUMN,
        LABEL_COLUMN,
    )
    test_rows = dataset.loc[test_text.index].copy()

    pipelines = {}
    for model_name, spec in MODEL_SPECS.items():
        if model_name not in metadata["models"]:
            raise ValueError(f"Phase 5 metadata does not contain {model_name}")
        pipeline = load_model_pipeline(spec["path"])
        _validate_pipeline(model_name, pipeline, metadata)
        pipelines[model_name] = pipeline

    classification_reports: dict[str, dict[str, Any]] = {}
    errors_by_model: dict[str, pd.DataFrame] = {}
    confidence_by_model: dict[str, dict[str, Any]] = {}
    for model_name, pipeline in pipelines.items():
        predictions = predict_sentiment(pipeline, test_text.tolist())
        classifier = pipeline.named_steps["classifier"]
        probabilities = pipeline.predict_proba(test_text.tolist())
        model_report = detailed_classification_metrics(
            test_labels.tolist(), predictions, SENTIMENT_LABELS
        )
        model_report["model_name"] = model_name
        model_report["test_samples"] = int(len(test_text))
        classification_reports[model_name] = model_report

        errors = extract_misclassifications(
            test_labels.tolist(),
            predictions,
            test_rows[TEXT_COLUMN].fillna("").astype(str).tolist(),
            test_rows[REVIEW_ID_COLUMN].tolist(),
            ratings=test_rows[RATING_COLUMN].tolist(),
            probabilities=probabilities,
            probability_labels=classifier.classes_,
        )
        errors_by_model[model_name] = errors
        confidence_by_model[model_name] = summarize_prediction_confidence(
            test_labels.tolist(),
            predictions,
            probabilities,
            probability_labels=classifier.classes_,
            high_threshold=HIGH_CONFIDENCE_THRESHOLD,
            low_threshold=LOW_CONFIDENCE_THRESHOLD,
        )

        save_metrics_json(model_report, MODEL_SPECS[model_name]["report_path"])
        errors.to_csv(
            MODEL_SPECS[model_name]["error_path"],
            index=False,
            encoding="utf-8",
        )

    comparison = compare_classification_reports(classification_reports)
    class_distribution = _class_distribution(dataset)
    class_distribution["text_column"] = MODEL_TEXT_COLUMN
    class_distribution["target_column"] = LABEL_COLUMN

    confidence_report = {
        "models": confidence_by_model,
        "interpretation": (
            "Confidence is the probability assigned to the predicted class. "
            "These probabilities are not guaranteed to be calibrated."
        ),
        "neutral_error_observations": {
            name: {
                "incorrect_neutral_count": values["incorrect_neutral_reviews"]["count"],
                "mean_confidence": values["incorrect_neutral_reviews"][
                    "mean_confidence"
                ],
                "high_confidence_count": values["incorrect_neutral_reviews"][
                    "high_confidence_count"
                ],
            }
            for name, values in confidence_by_model.items()
        },
    }

    cross_validation = cross_validate_pipelines(
        pipelines,
        train_text.tolist(),
        train_labels.tolist(),
        folds=CROSS_VALIDATION_FOLDS,
        random_state=metadata["random_state"],
    )
    selected_model = max(
        cross_validation["models"],
        key=lambda name: cross_validation["models"][name]["metrics"]["f1_macro"][
            "mean"
        ],
    )
    cross_validation["selected_model_by_mean_macro_f1"] = selected_model
    cross_validation["selection_reason"] = (
        "Selected by the higher mean macro F1 across stratified training-only "
        "folds. The final test set was not used for selection or tuning."
    )

    error_summaries = {
        name: _error_summary(errors) for name, errors in errors_by_model.items()
    }
    comparison.update(
        {
            "test_samples": int(len(test_text)),
            "class_order": SENTIMENT_LABELS,
            "test_set_model_selection": False,
            "cross_validation_selected_model": selected_model,
            "cross_validation_macro_f1_means": {
                name: values["metrics"]["f1_macro"]["mean"]
                for name, values in cross_validation["models"].items()
            },
            "error_analysis": error_summaries,
            "interpretation": (
                "Accuracy can be dominated by the majority positive class. "
                "Model selection uses training-only cross-validation macro F1, "
                "not test accuracy."
            ),
        }
    )
    comparison["models"] = comparison.pop("metrics")

    save_metrics_json(comparison, MODEL_COMPARISON_REPORT_PATH)
    save_metrics_json(
        cross_validation, CROSS_VALIDATION_REPORT_PATH
    )
    save_metrics_json(class_distribution, CLASS_DISTRIBUTION_REPORT_PATH)
    save_metrics_json(confidence_report, CONFIDENCE_ANALYSIS_REPORT_PATH)

    for model_name, result in classification_reports.items():
        confusion_path = EVALUATION_CONFUSION_FIGURES[model_name]
        plot_confusion_matrices(
            {model_name: result["confusion_matrix"]},
            confusion_path,
            labels=SENTIMENT_LABELS,
        )
    plot_model_comparison(
        comparison["models"], MODEL_PERFORMANCE_FIGURE_PATH
    )
    plot_per_class_f1(classification_reports, PER_CLASS_F1_FIGURE_PATH)
    plot_class_distribution(
        class_distribution["counts"], CLASS_DISTRIBUTION_FIGURE_PATH
    )
    plot_cross_validation(
        cross_validation["models"], CROSS_VALIDATION_FIGURE_PATH
    )
    plot_confidence_comparison(
        confidence_by_model, CONFIDENCE_FIGURE_PATH
    )

    print("Reconstructed Phase 5 split verified against saved metadata.")
    print(
        f"Training samples={len(train_text)}, test samples={len(test_text)}, "
        f"text={MODEL_TEXT_COLUMN}, target={LABEL_COLUMN}"
    )
    print(f"Class distribution: {class_distribution}")
    print("Held-out test metrics:")
    for model_name, result in classification_reports.items():
        report = result["classification_report"]
        print(
            f"  {model_name}: accuracy={report['accuracy']:.4f}, "
            f"macro_f1={report['macro avg']['f1-score']:.4f}, "
            f"weighted_f1={report['weighted avg']['f1-score']:.4f}"
        )
        print(f"    confusion matrix: {result['confusion_matrix']}")
        print(
            f"    errors={error_summaries[model_name]['error_count']}, "
            f"neutral errors="
            f"{confidence_by_model[model_name]['incorrect_neutral_reviews']['count']}, "
            f"high-confidence incorrect neutral="
            f"{confidence_by_model[model_name]['incorrect_neutral_reviews']['high_confidence_count']}"
        )
    print("Training-only cross-validation:")
    for model_name, result in cross_validation["models"].items():
        macro = result["metrics"]["f1_macro"]
        print(
            f"  {model_name}: macro_f1={macro['mean']:.4f} "
            f"+/- {macro['standard_deviation']:.4f}"
        )
    print(f"Selected model by CV macro F1: {selected_model}")
    print(f"Saved comparison report: {MODEL_COMPARISON_REPORT_PATH}")
    print(f"Saved cross-validation report: {CROSS_VALIDATION_REPORT_PATH}")
    print(f"Saved class distribution: {CLASS_DISTRIBUTION_REPORT_PATH}")
    print(f"Saved confidence analysis: {CONFIDENCE_ANALYSIS_REPORT_PATH}")
    print("Saved error analysis CSVs:")
    for model_name, spec in MODEL_SPECS.items():
        print(f"  {model_name}: {spec['error_path']}")


if __name__ == "__main__":
    main()
