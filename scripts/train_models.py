"""Train and save supervised sentiment classification pipelines."""

import json
import sys
import warnings
from datetime import datetime, timezone

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report

sys.stdout.reconfigure(encoding="ascii", errors="replace")

from feedback_sentiment.config import (
    LABEL_COLUMN,
    LOGISTIC_REGRESSION_MAX_ITER,
    LOGISTIC_REGRESSION_PIPELINE_PATH,
    MODEL_TEXT_COLUMN,
    MODEL_TRAINING_METADATA_PATH,
    NAIVE_BAYES_ALPHA,
    NAIVE_BAYES_PIPELINE_PATH,
    PREPROCESSED_DATASET_PATH,
    RANDOM_STATE,
    SENTIMENT_LABELS,
    TEST_SIZE,
)
from feedback_sentiment.data_loader import load_preprocessed_reviews
from feedback_sentiment.models import (
    create_logistic_regression_pipeline,
    create_naive_bayes_pipeline,
    predict_sentiment,
    prepare_model_split,
    save_model_pipeline,
    tfidf_configuration,
    train_model_pipeline,
)


def _classification_report(
    expected: pd.Series, predicted: list[str]
) -> dict[str, object]:
    """Build a stable report containing every configured sentiment class."""
    return classification_report(
        expected,
        predicted,
        labels=SENTIMENT_LABELS,
        output_dict=True,
        zero_division=0,
    )


def _print_classification_report(
    expected: pd.Series, predicted: list[str]
) -> None:
    """Print the preliminary held-out classification metrics."""
    print(
        classification_report(
            expected,
            predicted,
            labels=SENTIMENT_LABELS,
            zero_division=0,
        )
    )


def main() -> None:
    """Train both pipelines on the same stratified split and save artifacts."""
    dataset = load_preprocessed_reviews()
    train_text, test_text, train_labels, test_labels = prepare_model_split(
        dataset, text_column=MODEL_TEXT_COLUMN, target_column=LABEL_COLUMN
    )

    model_specs = [
        (
            "Multinomial Naive Bayes",
            create_naive_bayes_pipeline(alpha=NAIVE_BAYES_ALPHA),
            NAIVE_BAYES_PIPELINE_PATH,
        ),
        (
            "Logistic Regression",
            create_logistic_regression_pipeline(
                max_iter=LOGISTIC_REGRESSION_MAX_ITER,
                random_state=RANDOM_STATE,
            ),
            LOGISTIC_REGRESSION_PIPELINE_PATH,
        ),
    ]

    metadata: dict[str, object] = {
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(PREPROCESSED_DATASET_PATH),
        "training_samples": int(len(train_text)),
        "testing_samples": int(len(test_text)),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "text_column": MODEL_TEXT_COLUMN,
        "target_column": LABEL_COLUMN,
        "labels": SENTIMENT_LABELS,
        "label_distribution": {
            str(label): int(count)
            for label, count in dataset[LABEL_COLUMN].value_counts().items()
        },
        "tfidf_configuration": tfidf_configuration(),
        "models": {},
    }

    print(f"Dataset: {PREPROCESSED_DATASET_PATH}")
    print(
        f"Text column: {MODEL_TEXT_COLUMN}; target column: {LABEL_COLUMN}; "
        f"labels: {SENTIMENT_LABELS}"
    )
    print(
        f"Training samples: {len(train_text)}; testing samples: {len(test_text)}; "
        f"random_state={RANDOM_STATE}"
    )
    print(f"TF-IDF configuration: {metadata['tfidf_configuration']}")

    for model_name, pipeline, artifact_path in model_specs:
        print(f"\nTraining {model_name}...")
        captured_warnings = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            train_model_pipeline(pipeline, train_text.tolist(), train_labels.tolist())
            captured_warnings = [
                str(warning.message)
                for warning in caught
                if issubclass(warning.category, ConvergenceWarning)
            ]

        predictions = predict_sentiment(pipeline, test_text.tolist())
        print(f"{model_name} preliminary test classification report:")
        _print_classification_report(test_labels, predictions)
        if captured_warnings:
            print(f"WARNING: {len(captured_warnings)} convergence warning(s):")
            for warning_message in captured_warnings:
                print(f"  {warning_message}")
        else:
            print("Convergence warnings: none")

        save_model_pipeline(pipeline, artifact_path)
        model_entry = {
            "model_name": model_name,
            "artifact_path": str(artifact_path),
            "training_samples": int(len(train_text)),
            "testing_samples": int(len(test_text)),
            "classifier_configuration": (
                {"alpha": NAIVE_BAYES_ALPHA}
                if model_name == "Multinomial Naive Bayes"
                else {
                    "max_iter": LOGISTIC_REGRESSION_MAX_ITER,
                    "random_state": RANDOM_STATE,
                }
            ),
            "test_classification_report": _classification_report(
                test_labels, predictions
            ),
            "convergence_warnings": captured_warnings,
        }
        metadata["models"][model_name] = model_entry
        print(f"Saved fitted pipeline: {artifact_path}")

    MODEL_TRAINING_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_TRAINING_METADATA_PATH.open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2, ensure_ascii=True)
        metadata_file.write("\n")
    print(f"Saved training metadata: {MODEL_TRAINING_METADATA_PATH}")


if __name__ == "__main__":
    main()
