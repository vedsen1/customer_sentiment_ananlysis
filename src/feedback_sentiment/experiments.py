"""Reusable cross-validation harness and helpers for Phase 8 experiments."""

from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

from feedback_sentiment.config import (
    CV_N_REPEATS,
    CV_N_SPLITS,
    DATA_PROCESSED_DIR,
    EXP02_MAX_DF_VALUES,
    EXP02_MAX_FEATURES_VALUES,
    EXP02_MIN_DF_VALUES,
    EXP02_NGRAM_RANGES,
    EXP02_SUBLINEAR_TF_VALUES,
    LABEL_COLUMN,
    LOGISTIC_REGRESSION_MAX_ITER,
    LOGISTIC_REGRESSION_PIPELINE_PATH,
    MAX_POSITIVE_F1_DROP,
    MIN_FOLD_WINS,
    MIN_MACRO_F1_GAIN,
    MODEL_TEXT_COLUMN,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    RATING_COLUMN,
    REPORTS_DIR,
    REVIEW_ID_COLUMN,
    SENTIMENT_LABELS,
    TEST_SIZE,
    TEXT_COLUMN,
    TFIDF_MAX_DF,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    TFIDF_SUBLINEAR_TF,
)
from feedback_sentiment.models import (
    create_logistic_regression_pipeline,
    load_model_pipeline,
    prepare_model_split,
)
from feedback_sentiment.tfidf_features import create_tfidf_vectorizer

EXPECTED_LR_STEP_NAMES = ["tfidf", "classifier"]


def _sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_protected_manifest(
    directories: Sequence[Path] | None = None,
    excluded_dirs: Sequence[Path] | None = None,
    root_dir: Path | None = None,
) -> dict[str, str]:
    """Compute SHA-256 hashes for all files in protected directories."""
    if directories is None:
        directories = (MODELS_DIR, REPORTS_DIR, DATA_PROCESSED_DIR)
    if excluded_dirs is None:
        excluded_dirs = (REPORTS_DIR / "experiments",)
    if root_dir is None:
        root_dir = PROJECT_ROOT

    resolved_root = Path(root_dir).resolve()
    resolved_excluded = [Path(item).resolve() for item in excluded_dirs]

    manifest: dict[str, str] = {}
    for directory in directories:
        dir_path = Path(directory)
        if not dir_path.exists():
            continue
        for file_path in sorted(dir_path.rglob("*")):
            if not file_path.is_file():
                continue
            resolved_file = file_path.resolve()
            if any(
                resolved_file.is_relative_to(excluded)
                for excluded in resolved_excluded
            ):
                continue
            try:
                key = resolved_file.relative_to(resolved_root).as_posix()
            except ValueError:
                key = resolved_file.as_posix()
            manifest[key] = _sha256_file(resolved_file)
    return dict(sorted(manifest.items()))


def save_protected_manifest(
    output_path: Path,
    manifest: dict[str, str] | None = None,
) -> dict[str, str]:
    """Compute (if needed) and save a SHA-256 manifest as JSON."""
    data = compute_protected_manifest() if manifest is None else manifest
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=True)
        handle.write("\n")
    return data


def compare_manifests(
    before: dict[str, str], after: dict[str, str]
) -> dict[str, Any]:
    """Compare two SHA-256 manifests and report any changed, added, or removed files."""
    before_keys = set(before)
    after_keys = set(after)
    modified = sorted(
        key for key in before_keys & after_keys if before[key] != after[key]
    )
    added = sorted(after_keys - before_keys)
    removed = sorted(before_keys - after_keys)
    return {
        "unchanged": not (modified or added or removed),
        "modified": modified,
        "added": added,
        "removed": removed,
    }


def build_baseline_pipeline(
    pipeline_path: Path | None = LOGISTIC_REGRESSION_PIPELINE_PATH,
) -> Pipeline:
    """Return an unfitted clone of the saved Logistic Regression pipeline."""
    if pipeline_path is not None and Path(pipeline_path).is_file():
        loaded = load_model_pipeline(Path(pipeline_path))
        step_names = [name for name, _ in loaded.steps]
        if step_names != EXPECTED_LR_STEP_NAMES:
            raise ValueError(
                f"Expected pipeline steps {EXPECTED_LR_STEP_NAMES}, got {step_names}"
            )
        return clone(loaded)
    return create_logistic_regression_pipeline()


def _find_logreg_step_name(pipeline: Pipeline) -> str:
    """Locate the LogisticRegression step name inside a scikit-learn Pipeline."""
    for name, estimator in pipeline.steps:
        if isinstance(estimator, LogisticRegression):
            return name
    raise ValueError("Pipeline does not contain a LogisticRegression step")


def _assert_only_class_weight_differs(
    baseline: Pipeline,
    candidate: Pipeline,
    logreg_step: str,
) -> None:
    """Verify two pipelines have identical get_params() except class_weight."""
    base_steps = [name for name, _ in baseline.steps]
    cand_steps = [name for name, _ in candidate.steps]
    if base_steps != cand_steps:
        raise AssertionError(
            f"Pipeline step names differ: {base_steps} vs {cand_steps}"
        )

    base_params = baseline.get_params(deep=True)
    cand_params = candidate.get_params(deep=True)
    if set(base_params) != set(cand_params):
        raise AssertionError("Pipeline parameter keys do not match")

    target_key = f"{logreg_step}__class_weight"
    differing_keys: list[str] = []
    for key in sorted(base_params):
        base_val = base_params[key]
        cand_val = cand_params[key]
        # Estimator instances and the top-level 'steps' list are freshly cloned
        # objects, so compare their parameter dictionaries via deep keys instead.
        if key == "steps" or isinstance(base_val, BaseEstimator):
            if type(base_val) is not type(cand_val):
                differing_keys.append(key)
            continue
        if base_val != cand_val:
            differing_keys.append(key)

    if differing_keys != [target_key]:
        raise AssertionError(
            f"Expected only {target_key!r} to differ, got: {differing_keys}"
        )


def build_balanced_pipeline(
    base_pipeline: Pipeline | None = None,
) -> Pipeline:
    """Return an unfitted clone of baseline with class_weight='balanced'."""
    baseline = (
        build_baseline_pipeline() if base_pipeline is None else clone(base_pipeline)
    )
    logreg_step = _find_logreg_step_name(baseline)
    balanced = clone(baseline)
    balanced.set_params(**{f"{logreg_step}__class_weight": "balanced"})
    _assert_only_class_weight_differs(baseline, balanced, logreg_step)
    return balanced


def _infer_class_labels(labels: Sequence[str]) -> list[str]:
    """Use the project's fixed label order when possible, else sorted unique."""
    unique = set(labels)
    if unique.issubset(SENTIMENT_LABELS):
        return list(SENTIMENT_LABELS)
    return sorted(str(item) for item in unique)


def _align_probabilities(
    raw_proba: np.ndarray,
    estimator_classes: Sequence[Any],
    class_labels: Sequence[str],
) -> np.ndarray:
    """Reorder predicted probability columns to match class_labels."""
    class_to_col = {str(cls): idx for idx, cls in enumerate(estimator_classes)}
    aligned = np.zeros((raw_proba.shape[0], len(class_labels)), dtype=float)
    for target_col, label in enumerate(class_labels):
        if label in class_to_col:
            aligned[:, target_col] = raw_proba[:, class_to_col[label]]
    return aligned


def run_cv_experiment(
    pipelines: dict[str, Any],
    texts: Sequence[Any],
    labels: Sequence[str],
    n_splits: int = CV_N_SPLITS,
    n_repeats: int = CV_N_REPEATS,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run paired RepeatedStratifiedKFold CV and collect repeat-0 OOF outputs."""
    if not pipelines:
        raise ValueError("At least one pipeline is required")
    if len(texts) == 0 or len(texts) != len(labels):
        raise ValueError("texts and labels must be non-empty and aligned")

    texts_arr = np.asarray(list(texts), dtype=object)
    labels_arr = np.asarray([str(label) for label in labels], dtype=object)
    class_labels = _infer_class_labels(labels_arr.tolist())
    n_samples = len(texts_arr)

    splitter = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    # Generate all splits once so every pipeline uses identical folds.
    fold_splits = [
        (fold_idx, fold_idx // n_splits, fold_idx % n_splits, train_idx, val_idx)
        for fold_idx, (train_idx, val_idx) in enumerate(
            splitter.split(texts_arr, labels_arr)
        )
    ]

    fold_metadata = [
        {
            "fold_index": int(fold_idx),
            "repeat": int(repeat_idx),
            "split": int(split_idx),
            "train_indices": train_idx.tolist(),
            "val_indices": val_idx.tolist(),
        }
        for fold_idx, repeat_idx, split_idx, train_idx, val_idx in fold_splits
    ]

    models_out: dict[str, Any] = {}
    for name, template_pipeline in pipelines.items():
        fold_records: list[dict[str, Any]] = []
        oof_predictions: list[str | None] = [None] * n_samples
        oof_probabilities = np.full(
            (n_samples, len(class_labels)), np.nan, dtype=float
        )
        has_proba = True

        for fold_idx, repeat_idx, split_idx, train_idx, val_idx in fold_splits:
            estimator = clone(template_pipeline)
            x_train = texts_arr[train_idx].tolist()
            y_train = labels_arr[train_idx].tolist()
            x_val = texts_arr[val_idx].tolist()
            y_val = labels_arr[val_idx].tolist()

            start = time.perf_counter()
            estimator.fit(x_train, y_train)
            fit_seconds = time.perf_counter() - start

            vocab_size: int | None = None
            if hasattr(estimator, "named_steps"):
                for step_obj in estimator.named_steps.values():
                    if hasattr(step_obj, "vocabulary_"):
                        vocab_size = int(len(step_obj.vocabulary_))
                        break

            y_pred = [str(item) for item in estimator.predict(x_val)]

            precision, recall, f1, _ = precision_recall_fscore_support(
                y_val, y_pred, labels=class_labels, zero_division=0
            )
            acc = float(accuracy_score(y_val, y_pred))
            macro_f1 = float(
                f1_score(
                    y_val,
                    y_pred,
                    labels=class_labels,
                    average="macro",
                    zero_division=0,
                )
            )
            weighted_f1 = float(
                f1_score(
                    y_val,
                    y_pred,
                    labels=class_labels,
                    average="weighted",
                    zero_division=0,
                )
            )

            fold_records.append(
                {
                    "fold_index": int(fold_idx),
                    "repeat": int(repeat_idx),
                    "split": int(split_idx),
                    "val_indices": val_idx.tolist(),
                    "accuracy": acc,
                    "macro_f1": macro_f1,
                    "weighted_f1": weighted_f1,
                    "fit_time_seconds": float(fit_seconds),
                    "vocabulary_size": vocab_size,
                    "per_class": {
                        label: {
                            "precision": float(precision[idx]),
                            "recall": float(recall[idx]),
                            "f1": float(f1[idx]),
                        }
                        for idx, label in enumerate(class_labels)
                    },
                }
            )

            # Record out-of-fold predictions for repeat 0 only so every sample
            # has exactly one prediction for error-pattern analysis.
            if repeat_idx == 0:
                for pos, sample_idx in enumerate(val_idx):
                    oof_predictions[int(sample_idx)] = y_pred[pos]
                if has_proba and hasattr(estimator, "predict_proba"):
                    raw_proba = estimator.predict_proba(x_val)
                    aligned = _align_probabilities(
                        np.asarray(raw_proba, dtype=float),
                        estimator.classes_,
                        class_labels,
                    )
                    oof_probabilities[val_idx] = aligned
                else:
                    has_proba = False

        models_out[name] = {
            "fold_records": fold_records,
            "oof_predictions": oof_predictions,
            "oof_probabilities": (
                oof_probabilities.tolist() if has_proba else None
            ),
        }

    return {
        "n_splits": int(n_splits),
        "n_repeats": int(n_repeats),
        "total_folds": int(len(fold_splits)),
        "random_state": int(random_state),
        "n_samples": int(n_samples),
        "class_labels": class_labels,
        "folds": fold_metadata,
        "models": models_out,
    }


def _extract_metric_series(
    fold_records: Sequence[dict[str, Any]],
    class_labels: Sequence[str],
) -> dict[str, np.ndarray]:
    """Flatten per-fold scalar and per-class metrics into named 1D arrays."""
    series: dict[str, list[float]] = {
        "accuracy": [],
        "macro_f1": [],
        "weighted_f1": [],
        "fit_time_seconds": [],
    }
    has_vocab = bool(fold_records) and all(
        record.get("vocabulary_size") is not None for record in fold_records
    )
    if has_vocab:
        series["vocabulary_size"] = []
    for label in class_labels:
        series[f"{label}_precision"] = []
        series[f"{label}_recall"] = []
        series[f"{label}_f1"] = []

    for record in fold_records:
        series["accuracy"].append(float(record["accuracy"]))
        series["macro_f1"].append(float(record["macro_f1"]))
        series["weighted_f1"].append(float(record["weighted_f1"]))
        series["fit_time_seconds"].append(float(record["fit_time_seconds"]))
        if has_vocab:
            series["vocabulary_size"].append(float(record["vocabulary_size"]))
        for label in class_labels:
            cls_metrics = record["per_class"][label]
            series[f"{label}_precision"].append(float(cls_metrics["precision"]))
            series[f"{label}_recall"].append(float(cls_metrics["recall"]))
            series[f"{label}_f1"].append(float(cls_metrics["f1"]))

    return {key: np.asarray(values, dtype=float) for key, values in series.items()}


def _sample_std(values: np.ndarray) -> float:
    """Compute sample standard deviation (ddof=1) when >= 2 values exist."""
    if len(values) <= 1:
        return 0.0
    return float(np.std(values, ddof=1))


def summarize_cv_configuration(
    results: dict[str, Any],
    model_name: str,
) -> dict[str, dict[str, float]]:
    """Compute mean and sample std across folds for one evaluated pipeline."""
    class_labels = results["class_labels"]
    fold_records = results["models"][model_name]["fold_records"]
    series = _extract_metric_series(fold_records, class_labels)
    return {
        metric_name: {
            "mean": float(np.mean(values)),
            "std": _sample_std(values),
        }
        for metric_name, values in series.items()
    }


def summarize_paired(
    results: dict[str, Any],
    a_name: str,
    b_name: str,
) -> dict[str, Any]:
    """Summarize per-model metrics and paired (B minus A) fold differences."""
    class_labels = results["class_labels"]
    a_records = results["models"][a_name]["fold_records"]
    b_records = results["models"][b_name]["fold_records"]
    if len(a_records) != len(b_records):
        raise ValueError("Paired models must have the same number of folds")

    a_series = _extract_metric_series(a_records, class_labels)
    b_series = _extract_metric_series(b_records, class_labels)

    # Repeated CV folds share training rows and are not independent samples,
    # so paired t-test or Wilcoxon p-values would be anti-conservative and are
    # intentionally not computed.
    metrics_summary: dict[str, Any] = {}
    for metric_name, a_vals in a_series.items():
        if metric_name not in b_series:
            continue
        b_vals = b_series[metric_name]
        diffs = b_vals - a_vals
        metrics_summary[metric_name] = {
            a_name: {
                "mean": float(np.mean(a_vals)),
                "std": _sample_std(a_vals),
            },
            b_name: {
                "mean": float(np.mean(b_vals)),
                "std": _sample_std(b_vals),
            },
            "paired_diff_b_minus_a": {
                "mean": float(np.mean(diffs)),
                "std": _sample_std(diffs),
                "min": float(np.min(diffs)),
                "max": float(np.max(diffs)),
                "wins": int(np.sum(diffs > 0)),
                "ties": int(np.sum(diffs == 0)),
                "losses": int(np.sum(diffs < 0)),
                "n_folds": int(len(diffs)),
            },
        }

    return {
        "a_name": a_name,
        "b_name": b_name,
        "n_folds": int(len(a_records)),
        "p_value_computed": False,
        "p_value_note": (
            "Repeated CV folds overlap and are not independent; no p-value is computed."
        ),
        "metrics": metrics_summary,
    }


def evaluate_decision_criteria(
    summary: dict[str, Any],
    min_macro_f1_gain: float = MIN_MACRO_F1_GAIN,
    min_fold_wins: int = MIN_FOLD_WINS,
    max_positive_f1_drop: float = MAX_POSITIVE_F1_DROP,
) -> dict[str, bool]:
    """Evaluate pre-declared pass/fail criteria on the paired CV summary."""
    macro_diff = summary["metrics"]["macro_f1"]["paired_diff_b_minus_a"]
    pos_diff = summary["metrics"]["positive_f1"]["paired_diff_b_minus_a"]

    mean_macro_gain = float(macro_diff["mean"])
    fold_wins = int(macro_diff["wins"])
    positive_f1_drop = float(-pos_diff["mean"])

    # Round to 12 decimals at boundary comparisons to avoid IEEE-754 drift
    # such as (0.71 - 0.70) evaluating to 0.009999999999999953.
    criterion_1 = bool(round(mean_macro_gain, 12) >= round(min_macro_f1_gain, 12))
    criterion_2 = bool(fold_wins >= min_fold_wins)
    criterion_3 = bool(round(positive_f1_drop, 12) <= round(max_positive_f1_drop, 12))

    return {
        "criterion_1_macro_f1_gain": criterion_1,
        "criterion_2_fold_wins": criterion_2,
        "criterion_3_positive_f1_drop": criterion_3,
        "all_passed": bool(criterion_1 and criterion_2 and criterion_3),
    }


def build_tfidf_lr_pipeline(
    class_weight: str | dict[str, float] | None = None,
    ngram_range: tuple[int, int] = TFIDF_NGRAM_RANGE,
    min_df: int | float = TFIDF_MIN_DF,
    max_df: int | float = TFIDF_MAX_DF,
    max_features: int | None = TFIDF_MAX_FEATURES,
    sublinear_tf: bool = TFIDF_SUBLINEAR_TF,
    max_iter: int = LOGISTIC_REGRESSION_MAX_ITER,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Create an unfitted TF-IDF + Logistic Regression pipeline with explicit settings."""
    vectorizer = create_tfidf_vectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        ngram_range=tuple(ngram_range),
        sublinear_tf=sublinear_tf,
    )
    classifier = LogisticRegression(
        max_iter=max_iter,
        random_state=random_state,
        class_weight=class_weight,
    )
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def generate_exp02_tfidf_configs() -> list[dict[str, Any]]:
    """Build controlled one-factor-at-a-time TF-IDF experiment configurations."""
    reference = {
        "ngram_range": tuple(TFIDF_NGRAM_RANGE),
        "min_df": TFIDF_MIN_DF,
        "max_df": TFIDF_MAX_DF,
        "max_features": TFIDF_MAX_FEATURES,
        "sublinear_tf": TFIDF_SUBLINEAR_TF,
    }
    configs: list[dict[str, Any]] = [
        {
            "name": "orig_lr_baseline",
            "varied_factor": "baseline_unweighted",
            "class_weight": None,
            **reference,
        },
        {
            "name": "balanced_lr_baseline",
            "varied_factor": "baseline_balanced",
            "class_weight": "balanced",
            **reference,
        },
    ]

    for ngram in EXP02_NGRAM_RANGES:
        if tuple(ngram) == tuple(reference["ngram_range"]):
            continue
        configs.append(
            {
                "name": f"ngram_{ngram[0]}_{ngram[1]}",
                "varied_factor": "ngram_range",
                "class_weight": "balanced",
                **{**reference, "ngram_range": tuple(ngram)},
            }
        )

    for min_df in EXP02_MIN_DF_VALUES:
        if min_df == reference["min_df"]:
            continue
        configs.append(
            {
                "name": f"min_df_{min_df}",
                "varied_factor": "min_df",
                "class_weight": "balanced",
                **{**reference, "min_df": min_df},
            }
        )

    for max_df in EXP02_MAX_DF_VALUES:
        if max_df == reference["max_df"]:
            continue
        label = f"{int(round(max_df * 100)):03d}"
        configs.append(
            {
                "name": f"max_df_{label}",
                "varied_factor": "max_df",
                "class_weight": "balanced",
                **{**reference, "max_df": max_df},
            }
        )

    for sublinear_tf in EXP02_SUBLINEAR_TF_VALUES:
        if sublinear_tf == reference["sublinear_tf"]:
            continue
        configs.append(
            {
                "name": f"sublinear_tf_{str(sublinear_tf).lower()}",
                "varied_factor": "sublinear_tf",
                "class_weight": "balanced",
                **{**reference, "sublinear_tf": sublinear_tf},
            }
        )

    for max_features in EXP02_MAX_FEATURES_VALUES:
        if max_features == reference["max_features"]:
            continue
        configs.append(
            {
                "name": f"max_features_{max_features}",
                "varied_factor": "max_features",
                "class_weight": "balanced",
                **{**reference, "max_features": max_features},
            }
        )

    return configs


def build_combined_tfidf_config(
    stage1_summaries: dict[str, dict[str, dict[str, float]]],
    configs: Sequence[dict[str, Any]],
    baseline_name: str = "balanced_lr_baseline",
    max_positive_f1_drop: float = MAX_POSITIVE_F1_DROP,
) -> dict[str, Any] | None:
    """Combine per-factor Stage 1 winners when >= 2 factors improve macro F1."""
    base_cfg = next(cfg for cfg in configs if cfg["name"] == baseline_name)
    base_macro = stage1_summaries[baseline_name]["macro_f1"]["mean"]
    base_pos = stage1_summaries[baseline_name]["positive_f1"]["mean"]

    best_by_factor: dict[str, Any] = {}
    for factor in ("ngram_range", "min_df", "max_df", "sublinear_tf", "max_features"):
        factor_configs = [cfg for cfg in configs if cfg["varied_factor"] == factor]
        best_cfg = None
        best_macro = base_macro
        for cfg in factor_configs:
            summary = stage1_summaries[cfg["name"]]
            macro_val = summary["macro_f1"]["mean"]
            pos_drop = base_pos - summary["positive_f1"]["mean"]
            if macro_val > best_macro and pos_drop <= max_positive_f1_drop:
                best_macro = macro_val
                best_cfg = cfg
        if best_cfg is not None:
            best_by_factor[factor] = best_cfg[factor]

    if len(best_by_factor) < 2:
        return None

    combined = dict(base_cfg)
    combined["name"] = "combined_best_ofat"
    combined["varied_factor"] = "combined"
    combined.update(best_by_factor)
    return combined


def audit_train_test_text_overlap(
    dataset: Any,
    text_column: str = MODEL_TEXT_COLUMN,
    target_column: str = LABEL_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Inspect normalized text overlap across the train/test split without scoring."""
    train_text, test_text, _, _ = prepare_model_split(
        dataset,
        text_column=text_column,
        target_column=target_column,
        test_size=test_size,
        random_state=random_state,
    )
    train_rows = dataset.loc[train_text.index]
    test_rows = dataset.loc[test_text.index]

    train_norm = train_text.astype(str).str.strip().str.lower()
    test_norm = test_text.astype(str).str.strip().str.lower()
    overlap_texts = sorted(set(train_norm).intersection(set(test_norm)))

    columns = [
        col
        for col in (
            REVIEW_ID_COLUMN,
            "Clothing ID",
            "Age",
            "Title",
            RATING_COLUMN,
            target_column,
            "Department Name",
            "Class Name",
            TEXT_COLUMN,
            text_column,
        )
        if col in dataset.columns
    ]

    train_matches = train_rows.loc[train_norm.isin(overlap_texts), columns].to_dict(
        "records"
    )
    test_matches = test_rows.loc[test_norm.isin(overlap_texts), columns].to_dict(
        "records"
    )

    train_dup_mask = train_norm.duplicated(keep=False)
    within_train_extra_rows = int(train_norm.duplicated(keep="first").sum())
    within_train_groups = int(
        train_norm.loc[train_dup_mask].nunique()
    )

    test_dup_mask = test_norm.duplicated(keep="first")
    within_test_extra_rows = int(test_dup_mask.sum())

    return {
        "split_parameters": {
            "text_column": text_column,
            "target_column": target_column,
            "test_size": test_size,
            "random_state": random_state,
        },
        "train_rows": int(len(train_rows)),
        "test_rows": int(len(test_rows)),
        "cross_split_overlapping_normalized_texts": int(len(overlap_texts)),
        "train_rows_in_overlap": int(len(train_matches)),
        "test_rows_in_overlap": int(len(test_matches)),
        "test_overlap_share_pct": (
            float(len(test_matches) / len(test_rows) * 100.0)
            if len(test_rows)
            else 0.0
        ),
        "within_train_duplicate_normalized_extra_rows": within_train_extra_rows,
        "within_train_duplicate_normalized_groups": within_train_groups,
        "within_test_duplicate_normalized_extra_rows": within_test_extra_rows,
        "overlapping_train_records": train_matches,
        "overlapping_test_records": test_matches,
    }
