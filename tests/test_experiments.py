"""Unit and integration tests for Phase 8 experiment helpers."""

import math
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from feedback_sentiment.config import (
    LABEL_COLUMN,
    LOGISTIC_REGRESSION_PIPELINE_PATH,
    MODEL_TEXT_COLUMN,
    PREPROCESSED_DATASET_PATH,
    RANDOM_STATE,
    REVIEW_ID_COLUMN,
    TEST_SIZE,
)
from feedback_sentiment.data_loader import load_preprocessed_reviews
from feedback_sentiment.experiments import (
    build_balanced_pipeline,
    build_baseline_pipeline,
    compare_manifests,
    compute_protected_manifest,
    evaluate_decision_criteria,
    run_cv_experiment,
    summarize_paired,
)
from feedback_sentiment.models import prepare_model_split
from sklearn.utils.class_weight import compute_class_weight


def _make_synthetic_dataset(
    n_positive: int = 84, n_neutral: int = 18, n_negative: int = 18
) -> tuple[list[str], list[str]]:
    """Build ~120 imbalanced synthetic reviews with distinct class keywords."""
    texts: list[str] = []
    labels: list[str] = []
    for idx in range(n_positive):
        texts.append(f"love great comfortable soft item{idx}")
        labels.append("positive")
    for idx in range(n_neutral):
        texts.append(f"okay average ordinary standard item{idx}")
        labels.append("neutral")
    for idx in range(n_negative):
        texts.append(f"terrible poor scratchy awful item{idx}")
        labels.append("negative")
    return texts, labels


class FitRecorder(BaseEstimator, ClassifierMixin):
    """Test double that records fitted row counts and checks train/val separation."""

    shared_fit_records: list[tuple[int, set[str]]] = []

    def fit(self, X, y):
        self.classes_ = np.array(sorted(set(y)))
        self.majority_ = max(set(y), key=list(y).count)
        FitRecorder.shared_fit_records.append((len(X), set(X)))
        return self

    def predict(self, X):
        return np.array([self.majority_] * len(X))

    def predict_proba(self, X):
        probs = np.zeros((len(X), len(self.classes_)), dtype=float)
        maj_idx = list(self.classes_).index(self.majority_)
        probs[:, maj_idx] = 1.0
        return probs


def test_build_balanced_differs_only_in_class_weight_synthetic():
    synthetic = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=500, ngram_range=(1, 2))),
            ("classifier", LogisticRegression(max_iter=200, random_state=42)),
        ]
    )
    balanced = build_balanced_pipeline(synthetic)

    assert synthetic.named_steps["classifier"].class_weight is None
    assert balanced.named_steps["classifier"].class_weight == "balanced"
    assert (
        balanced.named_steps["classifier"].max_iter
        == synthetic.named_steps["classifier"].max_iter
    )
    assert (
        balanced.named_steps["tfidf"].max_features
        == synthetic.named_steps["tfidf"].max_features
    )


@pytest.mark.skipif(
    not LOGISTIC_REGRESSION_PIPELINE_PATH.is_file(),
    reason="Saved Logistic Regression artifact not present",
)
def test_build_balanced_differs_only_in_class_weight_saved_artifact():
    baseline = build_baseline_pipeline()
    balanced = build_balanced_pipeline(baseline)

    assert baseline.named_steps["classifier"].class_weight is None
    assert balanced.named_steps["classifier"].class_weight == "balanced"
    assert not hasattr(baseline.named_steps["classifier"], "coef_")
    assert not hasattr(balanced.named_steps["classifier"], "coef_")


def test_run_cv_experiment_paired_folds_oof_and_metrics():
    texts, labels = _make_synthetic_dataset()
    pipe_a = Pipeline(
        [
            ("tfidf", TfidfVectorizer(min_df=1)),
            ("classifier", LogisticRegression(max_iter=200, random_state=42)),
        ]
    )
    pipe_b = build_balanced_pipeline(pipe_a)

    results = run_cv_experiment(
        {"baseline": pipe_a, "balanced": pipe_b},
        texts,
        labels,
        n_splits=3,
        n_repeats=2,
        random_state=42,
    )

    assert results["total_folds"] == 6
    folds_a = results["models"]["baseline"]["fold_records"]
    folds_b = results["models"]["balanced"]["fold_records"]
    assert len(folds_a) == 6
    assert len(folds_b) == 6

    for rec_a, rec_b in zip(folds_a, folds_b):
        assert rec_a["val_indices"] == rec_b["val_indices"]
        for metric_key in ("accuracy", "macro_f1", "weighted_f1", "fit_time_seconds"):
            assert not math.isnan(rec_a[metric_key])
            assert not math.isnan(rec_b[metric_key])
        for cls_name in ("negative", "neutral", "positive"):
            for stat in ("precision", "recall", "f1"):
                assert not math.isnan(rec_a["per_class"][cls_name][stat])
                assert not math.isnan(rec_b["per_class"][cls_name][stat])

    # Repeat-0 OOF predictions cover every training index exactly once.
    oof_a = results["models"]["baseline"]["oof_predictions"]
    assert len(oof_a) == len(texts)
    assert all(pred is not None for pred in oof_a)

    repeat0_val_indices = [
        idx
        for fold in results["folds"]
        if fold["repeat"] == 0
        for idx in fold["val_indices"]
    ]
    assert sorted(repeat0_val_indices) == list(range(len(texts)))


def test_leakage_guard_fit_sees_only_fold_train_rows():
    # Give every sample a unique token so we can verify validation rows never enter fit().
    texts = [f"unique_row_token_{idx}" for idx in range(30)]
    labels = ["positive"] * 18 + ["neutral"] * 6 + ["negative"] * 6

    FitRecorder.shared_fit_records = []
    results = run_cv_experiment(
        {"recorder": FitRecorder()},
        texts,
        labels,
        n_splits=3,
        n_repeats=2,
        random_state=42,
    )

    assert len(FitRecorder.shared_fit_records) == 6
    for fold_info, (n_fit_rows, seen_texts) in zip(
        results["folds"], FitRecorder.shared_fit_records
    ):
        assert n_fit_rows == len(fold_info["train_indices"])
        assert n_fit_rows < len(texts)
        val_tokens = {texts[idx] for idx in fold_info["val_indices"]}
        assert seen_texts.isdisjoint(val_tokens)


def test_summarize_paired_computes_exact_differences_and_wins():
    def _rec(macro_f1: float, pos_f1: float):
        return {
            "accuracy": macro_f1,
            "macro_f1": macro_f1,
            "weighted_f1": macro_f1,
            "fit_time_seconds": 0.1,
            "per_class": {
                "negative": {"precision": 0.5, "recall": 0.5, "f1": 0.5},
                "neutral": {"precision": 0.4, "recall": 0.4, "f1": 0.4},
                "positive": {"precision": pos_f1, "recall": pos_f1, "f1": pos_f1},
            },
        }

    hand_results = {
        "class_labels": ["negative", "neutral", "positive"],
        "models": {
            "A": {"fold_records": [_rec(0.50, 0.90), _rec(0.52, 0.91), _rec(0.54, 0.92)]},
            "B": {"fold_records": [_rec(0.55, 0.89), _rec(0.51, 0.90), _rec(0.57, 0.91)]},
        },
    }
    summary = summarize_paired(hand_results, "A", "B")

    macro_diff = summary["metrics"]["macro_f1"]["paired_diff_b_minus_a"]
    # Diffs: +0.05, -0.01, +0.03 -> mean = 0.07 / 3, wins = 2
    assert macro_diff["mean"] == pytest.approx(0.07 / 3.0)
    assert macro_diff["min"] == pytest.approx(-0.01)
    assert macro_diff["max"] == pytest.approx(0.05)
    assert macro_diff["wins"] == 2
    assert summary["p_value_computed"] is False


def test_evaluate_decision_criteria_boundaries():
    def _summary(macro_gain: float, wins: int, pos_diff: float):
        return {
            "metrics": {
                "macro_f1": {
                    "paired_diff_b_minus_a": {"mean": macro_gain, "wins": wins}
                },
                "positive_f1": {
                    "paired_diff_b_minus_a": {"mean": pos_diff, "wins": 0}
                },
            }
        }

    passing = evaluate_decision_criteria(_summary(0.01, 12, -0.03))
    assert passing["criterion_1_macro_f1_gain"] is True
    assert passing["criterion_2_fold_wins"] is True
    assert passing["criterion_3_positive_f1_drop"] is True
    assert passing["all_passed"] is True

    fail_wins = evaluate_decision_criteria(_summary(0.01, 11, -0.02))
    assert fail_wins["criterion_2_fold_wins"] is False
    assert fail_wins["all_passed"] is False

    fail_pos_drop = evaluate_decision_criteria(_summary(0.02, 13, -0.031))
    assert fail_pos_drop["criterion_3_positive_f1_drop"] is False
    assert fail_pos_drop["all_passed"] is False


def test_balanced_class_weights_formula():
    labels = np.array(["A"] * 8 + ["B"] * 1 + ["C"] * 1)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array(["A", "B", "C"]),
        y=labels,
    )
    assert weights[0] == pytest.approx(10.0 / (3.0 * 8.0))
    assert weights[1] == pytest.approx(10.0 / 3.0)
    assert weights[2] == pytest.approx(10.0 / 3.0)


def test_protected_manifest_detects_modified_file(tmp_path: Path):
    protected_dir = tmp_path / "models"
    protected_dir.mkdir()
    excluded_dir = tmp_path / "reports" / "experiments"
    excluded_dir.mkdir(parents=True)

    target_file = protected_dir / "model.txt"
    target_file.write_text("v1", encoding="utf-8")
    (excluded_dir / "exp.txt").write_text("ignore me", encoding="utf-8")

    before = compute_protected_manifest(
        directories=[protected_dir, tmp_path / "reports"],
        excluded_dirs=[excluded_dir],
        root_dir=tmp_path,
    )
    assert "models/model.txt" in before
    assert "reports/experiments/exp.txt" not in before

    target_file.write_text("v2", encoding="utf-8")
    after = compute_protected_manifest(
        directories=[protected_dir, tmp_path / "reports"],
        excluded_dirs=[excluded_dir],
        root_dir=tmp_path,
    )
    diff = compare_manifests(before, after)
    assert diff["unchanged"] is False
    assert diff["modified"] == ["models/model.txt"]


@pytest.mark.skipif(
    not (
        PREPROCESSED_DATASET_PATH.is_file()
        and LOGISTIC_REGRESSION_PIPELINE_PATH.is_file()
    ),
    reason="Preprocessed dataset or model artifacts not present",
)
def test_integration_train_and_test_review_ids_disjoint():
    dataset = load_preprocessed_reviews()
    train_text, test_text, _, _ = prepare_model_split(
        dataset,
        text_column=MODEL_TEXT_COLUMN,
        target_column=LABEL_COLUMN,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_ids = set(dataset.loc[train_text.index, REVIEW_ID_COLUMN].tolist())
    test_ids = set(dataset.loc[test_text.index, REVIEW_ID_COLUMN].tolist())
    assert train_ids.isdisjoint(test_ids)


def test_exp02_config_generation_and_single_factor_isolation():
    from feedback_sentiment.experiments import generate_exp02_tfidf_configs

    configs = generate_exp02_tfidf_configs()
    by_name = {cfg["name"]: cfg for cfg in configs}

    assert "orig_lr_baseline" in by_name
    assert "balanced_lr_baseline" in by_name
    assert by_name["orig_lr_baseline"]["class_weight"] is None
    assert by_name["balanced_lr_baseline"]["class_weight"] == "balanced"

    ref = by_name["balanced_lr_baseline"]
    param_keys = ("ngram_range", "min_df", "max_df", "max_features", "sublinear_tf")
    assert {cfg["name"] for cfg in configs} >= {
        "ngram_1_1",
        "min_df_1",
        "min_df_3",
        "min_df_5",
        "max_df_090",
        "max_df_100",
        "sublinear_tf_false",
        "max_features_10000",
        "max_features_30000",
    }

    for cfg in configs:
        if cfg["name"] in ("orig_lr_baseline", "balanced_lr_baseline"):
            continue
        assert cfg["class_weight"] == "balanced"
        differing = [k for k in param_keys if cfg[k] != ref[k]]
        assert len(differing) == 1
        assert differing[0] == cfg["varied_factor"]


def test_exp02_pipeline_construction_parameter_changes():
    from feedback_sentiment.experiments import build_tfidf_lr_pipeline

    base_pipe = build_tfidf_lr_pipeline(class_weight="balanced")
    variant_pipe = build_tfidf_lr_pipeline(
        class_weight="balanced",
        ngram_range=(1, 1),
        min_df=3,
        max_df=0.90,
        max_features=10_000,
        sublinear_tf=False,
    )

    assert base_pipe.named_steps["classifier"].class_weight == "balanced"
    assert variant_pipe.named_steps["tfidf"].ngram_range == (1, 1)
    assert variant_pipe.named_steps["tfidf"].min_df == 3
    assert variant_pipe.named_steps["tfidf"].max_df == 0.90
    assert variant_pipe.named_steps["tfidf"].max_features == 10_000
    assert variant_pipe.named_steps["tfidf"].sublinear_tf is False


def test_exp02_paired_splits_and_vocab_tracking():
    from feedback_sentiment.experiments import (
        build_tfidf_lr_pipeline,
        summarize_cv_configuration,
    )

    texts, labels = _make_synthetic_dataset()
    pipe_a = build_tfidf_lr_pipeline(class_weight=None, min_df=1, max_features=500)
    pipe_b = build_tfidf_lr_pipeline(
        class_weight="balanced", ngram_range=(1, 1), min_df=1, max_features=500
    )

    results = run_cv_experiment(
        {"orig": pipe_a, "unigram": pipe_b},
        texts,
        labels,
        n_splits=3,
        n_repeats=2,
        random_state=42,
    )

    folds_a = results["models"]["orig"]["fold_records"]
    folds_b = results["models"]["unigram"]["fold_records"]
    assert len(folds_a) == len(folds_b) == 6
    for rec_a, rec_b in zip(folds_a, folds_b):
        assert rec_a["val_indices"] == rec_b["val_indices"]
        assert rec_a["vocabulary_size"] > rec_b["vocabulary_size"] > 0

    summary_b = summarize_cv_configuration(results, "unigram")
    assert "vocabulary_size" in summary_b
    assert summary_b["vocabulary_size"]["mean"] > 0


def test_exp02_train_fold_only_vectorizer_fitting():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from feedback_sentiment.experiments import build_tfidf_lr_pipeline

    seen_vocabs: list[set[str]] = []

    class SpyVectorizer(TfidfVectorizer):
        def fit_transform(self, raw_documents, y=None):
            result = super().fit_transform(raw_documents, y=y)
            seen_vocabs.append(set(self.vocabulary_.keys()))
            return result

    texts = [
        f"{'great love' if i < 18 else ('okay normal' if i < 24 else 'awful bad')} token{i}"
        for i in range(30)
    ]
    labels = ["positive"] * 18 + ["neutral"] * 6 + ["negative"] * 6
    pipe = build_tfidf_lr_pipeline(class_weight="balanced", min_df=1)
    pipe.steps[0] = ("tfidf", SpyVectorizer(min_df=1))

    results = run_cv_experiment(
        {"spy": pipe},
        texts,
        labels,
        n_splits=3,
        n_repeats=1,
        random_state=42,
    )

    assert len(seen_vocabs) == 3
    for fold_info, vocab in zip(results["folds"], seen_vocabs):
        for val_idx in fold_info["val_indices"]:
            assert f"token{val_idx}" not in vocab


def test_exp02_combined_config_selection():
    from feedback_sentiment.experiments import (
        build_combined_tfidf_config,
        generate_exp02_tfidf_configs,
    )

    configs = generate_exp02_tfidf_configs()
    summaries = {
        cfg["name"]: {
            "macro_f1": {"mean": 0.62},
            "positive_f1": {"mean": 0.91},
        }
        for cfg in configs
    }
    assert build_combined_tfidf_config(summaries, configs) is None

    summaries["min_df_3"]["macro_f1"]["mean"] = 0.63
    summaries["max_df_090"]["macro_f1"]["mean"] = 0.635
    combined = build_combined_tfidf_config(summaries, configs)
    assert combined is not None
    assert combined["name"] == "combined_best_ofat"
    assert combined["min_df"] == 3
    assert combined["max_df"] == 0.90


def test_exp02_result_serialization_and_duplicate_audit(tmp_path: Path):
    import json
    import pandas as pd
    from feedback_sentiment.evaluation import save_metrics_json
    from feedback_sentiment.experiments import audit_train_test_text_overlap

    rows = []
    for idx in range(25):
        sentiment = "positive" if idx < 17 else ("neutral" if idx < 21 else "negative")
        rows.append(
            {
                REVIEW_ID_COLUMN: idx,
                "Review Text": f"Sample review {idx}",
                MODEL_TEXT_COLUMN: "shared text" if idx in (0, 20) else f"unique text {idx}",
                LABEL_COLUMN: sentiment,
                "Rating": 5 if sentiment == "positive" else (3 if sentiment == "neutral" else 1),
            }
        )
    df = pd.DataFrame(rows)
    audit = audit_train_test_text_overlap(df)
    assert audit["train_rows"] + audit["test_rows"] == 25
    assert "cross_split_overlapping_normalized_texts" in audit

    out_path = save_metrics_json({"audit": audit}, tmp_path / "exp02_results.json")
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["audit"]["train_rows"] + loaded["audit"]["test_rows"] == 25
