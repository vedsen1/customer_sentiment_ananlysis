"""Read-only audit of the existing sentiment models, split, and artifacts."""

import json
import platform
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

sys.stdout.reconfigure(encoding="ascii", errors="replace")

from feedback_sentiment.config import (
    LABEL_COLUMN,
    LOGISTIC_REGRESSION_PIPELINE_PATH,
    MODEL_TEXT_COLUMN,
    MODEL_TRAINING_METADATA_PATH,
    MODELS_DIR,
    NAIVE_BAYES_PIPELINE_PATH,
    NORMALIZED_TEXT_COLUMN,
    PROJECT_ROOT,
    RANDOM_STATE,
    REVIEW_ID_COLUMN,
    SENTIMENT_LABELS,
    TEST_SIZE,
    TFIDF_LIGHT_VECTORIZER_PATH,
    TFIDF_NORMALIZED_VECTORIZER_PATH,
)
from feedback_sentiment.data_loader import load_preprocessed_reviews
from feedback_sentiment.models import prepare_model_split

AUDIT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "experiments"
    / "exp01_class_weight"
    / "audit_findings.json"
)


def _class_counts(series: pd.Series) -> dict[str, int]:
    """Return class counts in the configured sentiment label order."""
    counts = series.value_counts().reindex(SENTIMENT_LABELS, fill_value=0)
    return {label: int(counts[label]) for label in SENTIMENT_LABELS}


def _class_percentages(counts: dict[str, int]) -> dict[str, float]:
    """Convert class counts to percentages summing to 100."""
    total = sum(counts.values())
    return {
        label: float(counts[label] / total * 100.0) if total else 0.0
        for label in SENTIMENT_LABELS
    }


def _inspect_artifact(path: Path) -> dict[str, Any]:
    """Load a joblib artifact while capturing warnings and basic metadata."""
    stat = path.stat()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        obj = joblib.load(path)
    warning_messages = [
        f"{type(item.message).__name__}: {item.message}" for item in caught
    ]
    info: dict[str, Any] = {
        "name": path.name,
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "modified_utc": datetime.fromtimestamp(
            stat.st_mtime, tz=timezone.utc
        ).isoformat(),
        "object_type": f"{type(obj).__module__}.{type(obj).__name__}",
        "load_warnings": warning_messages,
    }
    if hasattr(obj, "steps"):
        info["is_pipeline"] = True
        info["step_names"] = [name for name, _ in obj.steps]
    else:
        info["is_pipeline"] = False
    return {"metadata": info, "object": obj}


def _extract_tfidf_params(vectorizer: Any) -> dict[str, Any]:
    """Extract the required TF-IDF parameters and fitted vocabulary size."""
    params = vectorizer.get_params()
    keys = [
        "ngram_range",
        "min_df",
        "max_df",
        "max_features",
        "sublinear_tf",
        "lowercase",
        "stop_words",
        "token_pattern",
        "norm",
        "use_idf",
        "smooth_idf",
    ]
    extracted = {}
    for key in keys:
        value = params.get(key)
        if isinstance(value, tuple):
            value = list(value)
        extracted[key] = value
    extracted["vocabulary_size"] = int(len(vectorizer.vocabulary_))
    return extracted


def _extract_logreg_params(clf: Any) -> dict[str, Any]:
    """Extract Logistic Regression hyperparameters and convergence state."""
    params = clf.get_params()
    keys = ["C", "class_weight", "penalty", "solver", "max_iter", "random_state"]
    extracted = {key: params.get(key) for key in keys}
    if hasattr(clf, "n_iter_"):
        extracted["n_iter_"] = [int(x) for x in np.ravel(clf.n_iter_)]
    if hasattr(clf, "classes_"):
        extracted["classes_"] = [str(x) for x in clf.classes_]
    return extracted


def run_audit() -> dict[str, Any]:
    """Run all read-only programmatic audit checks and return findings."""
    dataset = load_preprocessed_reviews()

    # Count empty normalized texts before prepare_model_split filters them.
    raw_norm = dataset[NORMALIZED_TEXT_COLUMN].fillna("").astype(str)
    empty_norm_mask = raw_norm.str.strip().eq("")
    empty_norm_total = int(empty_norm_mask.sum())

    # Recreate exact split used by scripts/train_models.py and scripts/evaluate_models.py.
    train_text, test_text, train_labels, test_labels = prepare_model_split(
        dataset,
        text_column=MODEL_TEXT_COLUMN,
        target_column=LABEL_COLUMN,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_rows = dataset.loc[train_text.index]
    test_rows = dataset.loc[test_text.index]

    train_ids = set(train_rows[REVIEW_ID_COLUMN].tolist())
    test_ids = set(test_rows[REVIEW_ID_COLUMN].tolist())
    id_overlap_count = int(len(train_ids.intersection(test_ids)))

    full_counts = _class_counts(dataset[LABEL_COLUMN])
    full_pcts = _class_percentages(full_counts)

    filtered_mask = ~empty_norm_mask & dataset[LABEL_COLUMN].notna()
    filtered_counts = _class_counts(dataset.loc[filtered_mask, LABEL_COLUMN])
    filtered_pcts = _class_percentages(filtered_counts)

    train_counts = _class_counts(train_labels)
    train_pcts = _class_percentages(train_counts)

    test_counts = _class_counts(test_labels)
    test_pcts_internal = _class_percentages(test_counts)

    max_train_diff_pp = max(
        abs(train_pcts[label] - filtered_pcts[label]) for label in SENTIMENT_LABELS
    )
    max_test_diff_pp = max(
        abs(test_pcts_internal[label] - filtered_pcts[label])
        for label in SENTIMENT_LABELS
    )
    stratified_within_1pp = bool(max(max_train_diff_pp, max_test_diff_pp) <= 1.0)

    train_empty_norm_count = int(
        train_text.fillna("").astype(str).str.strip().eq("").sum()
    )

    # Informational check: test reviews whose normalized text also appears in train.
    train_norm_set = set(train_text.astype(str).str.strip().str.lower())
    test_norm_series = test_text.astype(str).str.strip().str.lower()
    test_matching_train_norm_count = int(test_norm_series.isin(train_norm_set).sum())

    # Inspect all joblib artifacts under models/.
    artifact_paths = sorted(MODELS_DIR.glob("*.joblib"))
    loaded_artifacts: dict[str, dict[str, Any]] = {}
    for path in artifact_paths:
        loaded_artifacts[path.name] = _inspect_artifact(path)

    lr_pipeline = loaded_artifacts[LOGISTIC_REGRESSION_PIPELINE_PATH.name]["object"]
    nb_pipeline = loaded_artifacts[NAIVE_BAYES_PIPELINE_PATH.name]["object"]
    tfidf_norm = loaded_artifacts[TFIDF_NORMALIZED_VECTORIZER_PATH.name]["object"]

    metadata = json.loads(
        MODEL_TRAINING_METADATA_PATH.read_text(encoding="utf-8")
    )

    findings: dict[str, Any] = {
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "split": {
            "split_function": "feedback_sentiment.models.prepare_model_split",
            "parameters": {
                "text_column": MODEL_TEXT_COLUMN,
                "target_column": LABEL_COLUMN,
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
                "stratify": True,
            },
            "full_dataset_rows": int(len(dataset)),
            "filtered_non_empty_rows": int(filtered_mask.sum()),
            "train_rows": int(len(train_text)),
            "test_rows": int(len(test_text)),
            "full_class_counts": full_counts,
            "full_class_percentages": full_pcts,
            "filtered_class_counts": filtered_counts,
            "filtered_class_percentages": filtered_pcts,
            "train_class_counts": train_counts,
            "train_class_percentages": train_pcts,
            "test_class_counts": test_counts,
            "stratification_max_diff_pp": {
                "train_vs_filtered_full": float(max_train_diff_pp),
                "test_vs_filtered_full": float(max_test_diff_pp),
                "within_1_percentage_point": stratified_within_1pp,
            },
            "train_test_review_id_disjoint": bool(id_overlap_count == 0),
            "train_test_review_id_overlap_count": id_overlap_count,
            "test_reviews_with_normalized_text_in_train_count": (
                test_matching_train_norm_count
            ),
        },
        "text_input": {
            "model_text_column": MODEL_TEXT_COLUMN,
            "text_column_kind": "normalized",
            "empty_normalized_handling": (
                "prepare_model_split drops rows where text_normalized is not a "
                "non-empty string before calling train_test_split"
            ),
            "empty_normalized_in_full_dataset": empty_norm_total,
            "empty_normalized_in_train_set": train_empty_norm_count,
        },
        "tfidf": {
            "from_logistic_regression_pipeline": _extract_tfidf_params(
                lr_pipeline.named_steps["tfidf"]
            ),
            "from_saved_tfidf_normalized_artifact": _extract_tfidf_params(
                tfidf_norm
            ),
        },
        "models": {
            "logistic_regression_is_pipeline": bool(hasattr(lr_pipeline, "steps")),
            "logistic_regression_step_names": [
                name for name, _ in lr_pipeline.steps
            ],
            "logistic_regression_params": _extract_logreg_params(
                lr_pipeline.named_steps["classifier"]
            ),
            "logistic_regression_metadata_convergence_warnings": metadata["models"][
                "Logistic Regression"
            ]["convergence_warnings"],
            "naive_bayes_is_pipeline": bool(hasattr(nb_pipeline, "steps")),
            "naive_bayes_step_names": [name for name, _ in nb_pipeline.steps],
            "naive_bayes_alpha": float(
                nb_pipeline.named_steps["classifier"].alpha
            ),
        },
        "saved_artifacts": [
            loaded_artifacts[path.name]["metadata"] for path in artifact_paths
        ],
    }
    return findings


def main() -> None:
    """Run the read-only audit, print findings, and save JSON."""
    findings = run_audit()
    AUDIT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(findings, handle, indent=2, ensure_ascii=True)
        handle.write("\n")

    print("=== MODEL SETUP AUDIT (READ-ONLY) ===")
    print(f"Versions: {findings['versions']}")
    split = findings["split"]
    print(f"Split function: {split['split_function']} {split['parameters']}")
    print(
        f"Rows: full={split['full_dataset_rows']}, "
        f"filtered={split['filtered_non_empty_rows']}, "
        f"train={split['train_rows']}, test={split['test_rows']}"
    )
    print(f"Full class counts: {split['full_class_counts']}")
    print(
        "Full class pcts: "
        + str({k: round(v, 2) for k, v in split["full_class_percentages"].items()})
    )
    print(f"Train class counts: {split['train_class_counts']}")
    print(
        "Train class pcts: "
        + str({k: round(v, 2) for k, v in split["train_class_percentages"].items()})
    )
    print(f"Test class counts (counts only): {split['test_class_counts']}")
    print(f"Stratification check: {split['stratification_max_diff_pp']}")
    print(
        "Train/test review_id disjoint: "
        f"{split['train_test_review_id_disjoint']} "
        f"(overlap={split['train_test_review_id_overlap_count']})"
    )
    print(
        "Test rows with normalized text also in train (informational): "
        f"{split['test_reviews_with_normalized_text_in_train_count']}"
    )
    print(f"Text input: {findings['text_input']}")
    print(
        "TF-IDF (from LR pipeline): "
        f"{findings['tfidf']['from_logistic_regression_pipeline']}"
    )
    print(
        "TF-IDF (from tfidf_normalized.joblib): "
        f"{findings['tfidf']['from_saved_tfidf_normalized_artifact']}"
    )
    print(f"Models: {findings['models']}")
    print("Saved artifacts:")
    for item in findings["saved_artifacts"]:
        print(
            f"  - {item['name']}: size={item['size_bytes']}B, "
            f"modified={item['modified_utc']}, type={item['object_type']}, "
            f"warnings={item['load_warnings']}"
        )
    print(f"Saved audit findings to: {AUDIT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
