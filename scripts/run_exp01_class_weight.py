"""Phase 8 Experiment 1: test class_weight='balanced' on Logistic Regression."""

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

sys.stdout.reconfigure(encoding="ascii", errors="replace")

from feedback_sentiment.config import (
    CV_N_REPEATS,
    CV_N_SPLITS,
    EXPERIMENT_DIR,
    LABEL_COLUMN,
    LOGISTIC_REGRESSION_PIPELINE_PATH,
    MAX_POSITIVE_F1_DROP,
    MIN_FOLD_WINS,
    MIN_MACRO_F1_GAIN,
    MODEL_TEXT_COLUMN,
    RANDOM_STATE,
    RATING_COLUMN,
    REVIEW_ID_COLUMN,
    SENTIMENT_COLORS,
    SENTIMENT_LABELS,
    TEST_SIZE,
    TEXT_COLUMN,
)
from feedback_sentiment.data_loader import load_preprocessed_reviews
from feedback_sentiment.evaluation import save_metrics_json
from feedback_sentiment.experiments import (
    build_balanced_pipeline,
    build_baseline_pipeline,
    compare_manifests,
    compute_protected_manifest,
    evaluate_decision_criteria,
    run_cv_experiment,
    save_protected_manifest,
    summarize_paired,
)
from feedback_sentiment.models import (
    load_model_pipeline,
    predict_sentiment,
    prepare_model_split,
)

MODEL_COLORS = {
    "baseline": "#4472c4",
    "balanced": "#ed7d31",
}


def _confusion_summary(
    y_true: list[str], y_pred: list[str]
) -> dict[str, Any]:
    """Return count/percentage confusion matrices and top 3 error pairs."""
    counts = confusion_matrix(y_true, y_pred, labels=SENTIMENT_LABELS)
    row_totals = counts.sum(axis=1, keepdims=True)
    row_pct = np.divide(
        counts * 100.0,
        row_totals,
        out=np.zeros_like(counts, dtype=float),
        where=row_totals != 0,
    )
    total_errors = int(sum(t != p for t, p in zip(y_true, y_pred)))
    pairs = []
    for r_idx, actual in enumerate(SENTIMENT_LABELS):
        for c_idx, predicted in enumerate(SENTIMENT_LABELS):
            if actual == predicted:
                continue
            count = int(counts[r_idx, c_idx])
            share = float(count / total_errors * 100.0) if total_errors else 0.0
            pairs.append(
                {
                    "actual": actual,
                    "predicted": predicted,
                    "pair": f"{actual}_as_{predicted}",
                    "count": count,
                    "share_of_errors_pct": share,
                }
            )
    pairs.sort(key=lambda item: (-item["count"], item["pair"]))
    return {
        "labels": list(SENTIMENT_LABELS),
        "counts": counts.astype(int).tolist(),
        "row_normalized_pct": row_pct.tolist(),
        "total_errors": total_errors,
        "top_3_confusion_pairs": pairs[:3],
    }


def _error_rate_by_rating(
    ratings: pd.Series, y_true: list[str], y_pred: list[str]
) -> dict[str, dict[str, Any]]:
    """Compute error count, total count, and error rate for raw ratings 1-5."""
    is_error = np.asarray(y_true) != np.asarray(y_pred)
    result: dict[str, dict[str, Any]] = {}
    for rating in (1, 2, 3, 4, 5):
        mask = ratings.to_numpy() == rating
        total = int(mask.sum())
        errors = int(is_error[mask].sum()) if total else 0
        rate = float(errors / total * 100.0) if total else 0.0
        result[str(rating)] = {
            "total": total,
            "errors": errors,
            "error_rate_pct": rate,
        }
    return result


def _mean_neutral_prob_by_rating(
    ratings: pd.Series, probs: np.ndarray
) -> dict[str, float]:
    """Compute mean predicted probability of 'neutral' per raw rating 1-5."""
    neutral_col = SENTIMENT_LABELS.index("neutral")
    neutral_probs = probs[:, neutral_col]
    result: dict[str, float] = {}
    for rating in (1, 2, 3, 4, 5):
        mask = ratings.to_numpy() == rating
        result[str(rating)] = float(neutral_probs[mask].mean()) if mask.any() else 0.0
    return result


def _class_distribution(labels: list[str]) -> dict[str, Any]:
    """Return counts and percentages in fixed SENTIMENT_LABELS order."""
    series = pd.Series(labels)
    counts = series.value_counts().reindex(SENTIMENT_LABELS, fill_value=0)
    total = int(counts.sum())
    return {
        "counts": {label: int(counts[label]) for label in SENTIMENT_LABELS},
        "percentages": {
            label: float(counts[label] / total * 100.0) if total else 0.0
            for label in SENTIMENT_LABELS
        },
    }


def _error_rate_by_word_quartile(
    raw_texts: pd.Series, y_true: list[str], y_pred: list[str]
) -> dict[str, dict[str, Any]]:
    """Compute error rate across word-count quartiles of original review text."""
    word_counts = raw_texts.fillna("").astype(str).map(lambda text: len(text.split()))
    # Rank before qcut so duplicate boundary counts split cleanly into 4 quartiles.
    quartile_codes = pd.qcut(
        word_counts.rank(method="first"),
        q=4,
        labels=["Q1", "Q2", "Q3", "Q4"],
    )
    is_error = np.asarray(y_true) != np.asarray(y_pred)
    result: dict[str, dict[str, Any]] = {}
    for q_label in ("Q1", "Q2", "Q3", "Q4"):
        mask = (quartile_codes == q_label).to_numpy()
        total = int(mask.sum())
        errors = int(is_error[mask].sum()) if total else 0
        q_words = word_counts.to_numpy()[mask]
        result[q_label] = {
            "total": total,
            "errors": errors,
            "error_rate_pct": float(errors / total * 100.0) if total else 0.0,
            "min_words": int(q_words.min()) if total else 0,
            "max_words": int(q_words.max()) if total else 0,
        }
    return result


def _plot_per_class_f1(
    paired_summary: dict[str, Any], output_path: Path
) -> Path:
    """Plot grouped bars of baseline vs balanced per-class F1 with std error bars."""
    metrics = paired_summary["metrics"]
    x = np.arange(len(SENTIMENT_LABELS))
    width = 0.35

    base_means = [metrics[f"{label}_f1"]["baseline"]["mean"] for label in SENTIMENT_LABELS]
    base_stds = [metrics[f"{label}_f1"]["baseline"]["std"] for label in SENTIMENT_LABELS]
    bal_means = [metrics[f"{label}_f1"]["balanced"]["mean"] for label in SENTIMENT_LABELS]
    bal_stds = [metrics[f"{label}_f1"]["balanced"]["std"] for label in SENTIMENT_LABELS]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_a = ax.bar(
        x - width / 2,
        base_means,
        width,
        yerr=base_stds,
        capsize=4,
        label="baseline (class_weight=None)",
        color=MODEL_COLORS["baseline"],
    )
    bars_b = ax.bar(
        x + width / 2,
        bal_means,
        width,
        yerr=bal_stds,
        capsize=4,
        label="balanced (class_weight='balanced')",
        color=MODEL_COLORS["balanced"],
    )
    ax.bar_label(bars_a, fmt="%.3f", padding=4, fontsize=8)
    ax.bar_label(bars_b, fmt="%.3f", padding=4, fontsize=8)
    ax.set(
        title="Exp 01: Per-Class F1 Across 15 CV Folds (5x3 Stratified)",
        xlabel="Sentiment class",
        ylabel="F1 score (mean +/- std)",
        xticks=x,
        xticklabels=SENTIMENT_LABELS,
        ylim=(0, 1.08),
    )
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_oof_confusion_matrices(
    conf_a: dict[str, Any],
    conf_b: dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot side-by-side row-normalized repeat-0 OOF confusion matrices."""
    panels = [
        ("baseline (OOF repeat 0)", conf_a),
        ("balanced (OOF repeat 0)", conf_b),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (title, conf) in zip(axes, panels):
        counts = np.asarray(conf["counts"], dtype=int)
        pcts = np.asarray(conf["row_normalized_pct"], dtype=float)
        annot = np.empty(counts.shape, dtype=object)
        for r in range(counts.shape[0]):
            for c in range(counts.shape[1]):
                annot[r, c] = f"{counts[r, c]}\n{pcts[r, c]:.1f}%"
        sns.heatmap(
            pcts,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            xticklabels=SENTIMENT_LABELS,
            yticklabels=SENTIMENT_LABELS,
            cbar=True,
            ax=ax,
        )
        ax.set(
            title=title,
            xlabel="Predicted sentiment",
            ylabel="Actual sentiment",
        )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_paired_macro_f1_differences(
    cv_results: dict[str, Any],
    paired_summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot balanced minus baseline macro-F1 across each of the 15 CV folds."""
    a_folds = cv_results["models"]["baseline"]["fold_records"]
    b_folds = cv_results["models"]["balanced"]["fold_records"]
    diffs = [b["macro_f1"] - a["macro_f1"] for a, b in zip(a_folds, b_folds)]
    fold_ids = [f"R{rec['repeat']+1}-F{rec['split']+1}" for rec in a_folds]
    mean_diff = paired_summary["metrics"]["macro_f1"]["paired_diff_b_minus_a"]["mean"]

    bar_colors = [
        SENTIMENT_COLORS["positive"] if d > 0 else SENTIMENT_COLORS["negative"]
        for d in diffs
    ]
    x = np.arange(len(diffs))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x, diffs, color=bar_colors, alpha=0.85)
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="-", label="Zero difference")
    ax.axhline(
        mean_diff,
        color="#1f77b4",
        linewidth=1.5,
        linestyle="--",
        label=f"Mean diff = {mean_diff:+.4f}",
    )
    ax.set(
        title="Exp 01: Paired Macro-F1 Difference (balanced minus baseline)",
        xlabel="CV fold (Repeat-Split)",
        ylabel="Macro-F1 difference (B - A)",
        xticks=x,
        xticklabels=fold_ids,
    )
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_error_rate_by_rating(
    err_a: dict[str, dict[str, Any]],
    err_b: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot repeat-0 OOF error rate (%) by raw star rating (1 to 5)."""
    ratings = ["1", "2", "3", "4", "5"]
    x = np.arange(len(ratings))
    width = 0.35
    vals_a = [err_a[r]["error_rate_pct"] for r in ratings]
    vals_b = [err_b[r]["error_rate_pct"] for r in ratings]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_a = ax.bar(
        x - width / 2,
        vals_a,
        width,
        label="baseline",
        color=MODEL_COLORS["baseline"],
    )
    bars_b = ax.bar(
        x + width / 2,
        vals_b,
        width,
        label="balanced",
        color=MODEL_COLORS["balanced"],
    )
    ax.bar_label(bars_a, fmt="%.1f%%", padding=3, fontsize=8)
    ax.bar_label(bars_b, fmt="%.1f%%", padding=3, fontsize=8)
    ax.set(
        title="Exp 01: OOF Error Rate by Raw Star Rating (Repeat 0)",
        xlabel="Star rating",
        ylabel="Error rate (%)",
        xticks=x,
        xticklabels=ratings,
        ylim=(0, 108),
    )
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _summarize_single_config(
    fold_records: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Compute mean and sample std across folds for one configuration."""
    keys = ["accuracy", "macro_f1", "weighted_f1", "fit_time_seconds"]
    values: dict[str, list[float]] = {k: [] for k in keys}
    for label in SENTIMENT_LABELS:
        for stat in ("precision", "recall", "f1"):
            values[f"{label}_{stat}"] = []

    for rec in fold_records:
        for k in keys:
            values[k].append(float(rec[k]))
        for label in SENTIMENT_LABELS:
            for stat in ("precision", "recall", "f1"):
                values[f"{label}_{stat}"].append(float(rec["per_class"][label][stat]))

    summary: dict[str, dict[str, float]] = {}
    for k, arr_list in values.items():
        arr = np.asarray(arr_list, dtype=float)
        summary[k] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        }
    return summary


def main() -> None:
    """Run Phase 8 Experiment 1 with strict test-set isolation."""
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_before_path = EXPERIMENT_DIR / "protected_files_manifest_before.json"
    manifest_after_path = EXPERIMENT_DIR / "protected_files_manifest_after.json"
    manifest_before = save_protected_manifest(manifest_before_path)

    # 1. Load data and recreate the exact Phase 5 split.
    dataset = load_preprocessed_reviews()
    train_text, test_text, train_labels, test_labels = prepare_model_split(
        dataset,
        text_column=MODEL_TEXT_COLUMN,
        target_column=LABEL_COLUMN,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_rows = dataset.loc[train_text.index].copy()

    # HARD RULE 1: Inspect the test set ONLY to count rows/labels and verify
    # disjoint review_ids, then drop all test references immediately.
    test_rows_meta = dataset.loc[test_text.index, [REVIEW_ID_COLUMN, LABEL_COLUMN]]
    test_row_count = int(len(test_rows_meta))
    test_class_counts = {
        label: int(test_rows_meta[LABEL_COLUMN].eq(label).sum())
        for label in SENTIMENT_LABELS
    }
    train_ids = set(train_rows[REVIEW_ID_COLUMN].tolist())
    test_ids = set(test_rows_meta[REVIEW_ID_COLUMN].tolist())
    assert train_ids.isdisjoint(test_ids), "Train/test review_ids overlap!"
    del test_text, test_labels, test_rows_meta, test_ids

    print(
        f"Training rows: {len(train_text)} | "
        f"Held-out test rows verified untouched: {test_row_count} "
        f"(counts={test_class_counts}, review_id disjoint=True)"
    )

    # 2. Compute and print implied 'balanced' class weights on training labels.
    y_train_list = train_labels.tolist()
    x_train_list = train_text.tolist()
    weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=np.asarray(SENTIMENT_LABELS),
        y=np.asarray(y_train_list),
    )
    class_weights = {
        label: float(weight) for label, weight in zip(SENTIMENT_LABELS, weights_arr)
    }
    print("Implied class_weight='balanced' on training set:")
    for label, weight in class_weights.items():
        print(f"  {label}: {weight:.6f}")

    # 3. Build configurations.
    baseline_pipe = build_baseline_pipeline()
    balanced_pipe = build_balanced_pipeline(baseline_pipe)
    dummy_pipe = DummyClassifier(strategy="most_frequent")
    pipelines = {
        "baseline": baseline_pipe,
        "balanced": balanced_pipe,
        "dummy_most_frequent": dummy_pipe,
    }

    # 4. Reproduction check on TRAINING set only.
    saved_lr = load_model_pipeline(LOGISTIC_REGRESSION_PIPELINE_PATH)
    reproduced_lr = clone(baseline_pipe)
    reproduced_lr.fit(x_train_list, y_train_list)
    saved_train_preds = predict_sentiment(saved_lr, x_train_list)
    reproduced_train_preds = predict_sentiment(reproduced_lr, x_train_list)
    agreement_count = sum(
        a == b for a, b in zip(saved_train_preds, reproduced_train_preds)
    )
    agreement_pct = float(agreement_count / len(x_train_list) * 100.0)
    print(
        f"Baseline reproduction check (training set only): "
        f"{agreement_count}/{len(x_train_list)} agree ({agreement_pct:.4f}%)"
    )
    if agreement_pct < 99.0:
        print("WARNING: baseline reproduction agreement is below 99%!")

    # 5. Run paired 5x3 RepeatedStratifiedKFold CV on training data only.
    cv_results = run_cv_experiment(
        pipelines=pipelines,
        texts=x_train_list,
        labels=y_train_list,
        n_splits=CV_N_SPLITS,
        n_repeats=CV_N_REPEATS,
        random_state=RANDOM_STATE,
    )

    # 6. Print compact per-configuration CV table.
    config_summaries = {
        name: _summarize_single_config(cv_results["models"][name]["fold_records"])
        for name in ("baseline", "balanced", "dummy_most_frequent")
    }
    print("\n=== CV SUMMARY (15 folds: 5 splits x 3 repeats, train only) ===")
    header = (
        f"{'Configuration':<22} {'Acc':>13} {'Macro-F1':>13} {'Wtd-F1':>13} "
        f"{'Neg-F1':>13} {'Neu-F1':>13} {'Pos-F1':>13}"
    )
    print(header)
    print("-" * len(header))
    for name in ("baseline", "balanced", "dummy_most_frequent"):
        s = config_summaries[name]
        print(
            f"{name:<22} "
            f"{s['accuracy']['mean']:.4f}+/-{s['accuracy']['std']:.3f} "
            f"{s['macro_f1']['mean']:.4f}+/-{s['macro_f1']['std']:.3f} "
            f"{s['weighted_f1']['mean']:.4f}+/-{s['weighted_f1']['std']:.3f} "
            f"{s['negative_f1']['mean']:.4f}+/-{s['negative_f1']['std']:.3f} "
            f"{s['neutral_f1']['mean']:.4f}+/-{s['neutral_f1']['std']:.3f} "
            f"{s['positive_f1']['mean']:.4f}+/-{s['positive_f1']['std']:.3f}"
        )

    print("\nPer-class Precision / Recall / F1 (mean +/- std):")
    for name in ("baseline", "balanced", "dummy_most_frequent"):
        s = config_summaries[name]
        parts = []
        for label in SENTIMENT_LABELS:
            parts.append(
                f"{label}[P={s[f'{label}_precision']['mean']:.4f}+/-{s[f'{label}_precision']['std']:.3f}, "
                f"R={s[f'{label}_recall']['mean']:.4f}+/-{s[f'{label}_recall']['std']:.3f}, "
                f"F1={s[f'{label}_f1']['mean']:.4f}+/-{s[f'{label}_f1']['std']:.3f}]"
            )
        print(f"  {name}: " + " | ".join(parts))

    # 7. Paired summary and decision criteria.
    paired_summary = summarize_paired(cv_results, "baseline", "balanced")
    criteria = evaluate_decision_criteria(
        paired_summary,
        min_macro_f1_gain=MIN_MACRO_F1_GAIN,
        min_fold_wins=MIN_FOLD_WINS,
        max_positive_f1_drop=MAX_POSITIVE_F1_DROP,
    )
    print("\n=== PAIRED COMPARISON (balanced minus baseline) ===")
    for metric_key in (
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "negative_precision",
        "negative_recall",
        "negative_f1",
        "neutral_precision",
        "neutral_recall",
        "neutral_f1",
        "positive_precision",
        "positive_recall",
        "positive_f1",
        "fit_time_seconds",
    ):
        diff = paired_summary["metrics"][metric_key]["paired_diff_b_minus_a"]
        print(
            f"  {metric_key:<19}: mean={diff['mean']:+.4f}, std={diff['std']:.4f}, "
            f"min={diff['min']:+.4f}, max={diff['max']:+.4f}, wins={diff['wins']}/{diff['n_folds']}"
        )

    print("\n=== PRE-DECLARED DECISION CRITERIA ===")
    print(
        f"  Criterion 1 (mean macro-F1 gain >= {MIN_MACRO_F1_GAIN}): "
        f"{'PASS' if criteria['criterion_1_macro_f1_gain'] else 'FAIL'}"
    )
    print(
        f"  Criterion 2 (macro-F1 fold wins >= {MIN_FOLD_WINS}/15): "
        f"{'PASS' if criteria['criterion_2_fold_wins'] else 'FAIL'}"
    )
    print(
        f"  Criterion 3 (positive F1 drop <= {MAX_POSITIVE_F1_DROP}): "
        f"{'PASS' if criteria['criterion_3_positive_f1_drop'] else 'FAIL'}"
    )
    print(
        f"  Overall verdict: {'PASS' if criteria['all_passed'] else 'FAIL'} "
        "(verdict is advisory; no model has been changed)"
    )

    # 8. Error-pattern analysis on repeat-0 OOF predictions of baseline & balanced.
    oof_pred_a = [str(p) for p in cv_results["models"]["baseline"]["oof_predictions"]]
    oof_pred_b = [str(p) for p in cv_results["models"]["balanced"]["oof_predictions"]]
    oof_prob_a = np.asarray(
        cv_results["models"]["baseline"]["oof_probabilities"], dtype=float
    )
    oof_prob_b = np.asarray(
        cv_results["models"]["balanced"]["oof_probabilities"], dtype=float
    )

    conf_a = _confusion_summary(y_train_list, oof_pred_a)
    conf_b = _confusion_summary(y_train_list, oof_pred_b)
    err_rating_a = _error_rate_by_rating(train_rows[RATING_COLUMN], y_train_list, oof_pred_a)
    err_rating_b = _error_rate_by_rating(train_rows[RATING_COLUMN], y_train_list, oof_pred_b)
    neutral_prob_a = _mean_neutral_prob_by_rating(train_rows[RATING_COLUMN], oof_prob_a)
    neutral_prob_b = _mean_neutral_prob_by_rating(train_rows[RATING_COLUMN], oof_prob_b)
    err_quartile_a = _error_rate_by_word_quartile(
        train_rows[TEXT_COLUMN], y_train_list, oof_pred_a
    )
    err_quartile_b = _error_rate_by_word_quartile(
        train_rows[TEXT_COLUMN], y_train_list, oof_pred_b
    )

    error_analysis = {
        "scope": "repeat-0 out-of-fold predictions on training set",
        "true_class_distribution": _class_distribution(y_train_list),
        "baseline": {
            "confusion": conf_a,
            "predicted_class_distribution": _class_distribution(oof_pred_a),
            "error_rate_by_rating": err_rating_a,
            "mean_neutral_prob_by_rating": neutral_prob_a,
            "error_rate_by_word_quartile": err_quartile_a,
        },
        "balanced": {
            "confusion": conf_b,
            "predicted_class_distribution": _class_distribution(oof_pred_b),
            "error_rate_by_rating": err_rating_b,
            "mean_neutral_prob_by_rating": neutral_prob_b,
            "error_rate_by_word_quartile": err_quartile_b,
        },
    }

    print("\n=== REPEAT-0 OOF ERROR ANALYSIS (TRAIN ONLY) ===")
    print(f"Baseline top 3 confusion pairs: {conf_a['top_3_confusion_pairs']}")
    print(f"Balanced top 3 confusion pairs: {conf_b['top_3_confusion_pairs']}")
    print(f"Baseline predicted dist (%): {error_analysis['baseline']['predicted_class_distribution']['percentages']}")
    print(f"Balanced predicted dist (%): {error_analysis['balanced']['predicted_class_distribution']['percentages']}")

    # Save 10 random examples for each of the top 2 baseline confusion pairs.
    top_2_pairs = [item["pair"] for item in conf_a["top_3_confusion_pairs"][:2]]
    oof_table = pd.DataFrame(
        {
            "review_id": train_rows[REVIEW_ID_COLUMN].tolist(),
            "rating": train_rows[RATING_COLUMN].tolist(),
            "true_sentiment": y_train_list,
            "baseline_pred": oof_pred_a,
            "balanced_pred": oof_pred_b,
            "baseline_prob_negative": oof_prob_a[:, 0],
            "baseline_prob_neutral": oof_prob_a[:, 1],
            "baseline_prob_positive": oof_prob_a[:, 2],
            "balanced_prob_negative": oof_prob_b[:, 0],
            "balanced_prob_neutral": oof_prob_b[:, 1],
            "balanced_prob_positive": oof_prob_b[:, 2],
        }
    )
    oof_table.to_csv(
        EXPERIMENT_DIR / "exp01_oof_predictions.csv",
        index=False,
        encoding="utf-8",
    )

    example_frames = []
    full_texts = train_rows[TEXT_COLUMN].fillna("").astype(str).tolist()
    oof_with_text = oof_table[
        ["review_id", "rating", "true_sentiment", "baseline_pred", "balanced_pred"]
    ].copy()
    oof_with_text["review_text"] = full_texts
    oof_with_text["baseline_error_pair"] = (
        oof_with_text["true_sentiment"] + "_as_" + oof_with_text["baseline_pred"]
    )
    for pair_name in top_2_pairs:
        subset = oof_with_text.loc[oof_with_text["baseline_error_pair"].eq(pair_name)]
        n_pick = min(10, len(subset))
        sampled = subset.sample(n=n_pick, random_state=RANDOM_STATE)
        example_frames.append(sampled)
    error_examples_df = pd.concat(example_frames, ignore_index=True)
    error_examples_df.to_csv(
        EXPERIMENT_DIR / "exp01_error_examples.csv",
        index=False,
        encoding="utf-8",
    )

    # Save fold-level CSV (one row per configuration per fold).
    fold_rows = []
    for model_name in ("baseline", "balanced", "dummy_most_frequent"):
        for rec in cv_results["models"][model_name]["fold_records"]:
            row = {
                "configuration": model_name,
                "fold_index": rec["fold_index"],
                "repeat": rec["repeat"],
                "split": rec["split"],
                "accuracy": rec["accuracy"],
                "macro_f1": rec["macro_f1"],
                "weighted_f1": rec["weighted_f1"],
                "fit_time_seconds": rec["fit_time_seconds"],
            }
            for label in SENTIMENT_LABELS:
                row[f"{label}_precision"] = rec["per_class"][label]["precision"]
                row[f"{label}_recall"] = rec["per_class"][label]["recall"]
                row[f"{label}_f1"] = rec["per_class"][label]["f1"]
            fold_rows.append(row)
    pd.DataFrame(fold_rows).to_csv(
        EXPERIMENT_DIR / "exp01_fold_metrics.csv",
        index=False,
        encoding="utf-8",
    )

    # 9. Generate the 4 required figures.
    _plot_per_class_f1(
        paired_summary, EXPERIMENT_DIR / "exp01_per_class_f1.png"
    )
    _plot_oof_confusion_matrices(
        conf_a, conf_b, EXPERIMENT_DIR / "exp01_oof_confusion_matrices.png"
    )
    _plot_paired_macro_f1_differences(
        cv_results,
        paired_summary,
        EXPERIMENT_DIR / "exp01_paired_macro_f1_differences.png",
    )
    _plot_error_rate_by_rating(
        err_rating_a, err_rating_b, EXPERIMENT_DIR / "exp01_error_rate_by_rating.png"
    )

    # 10. Save consolidated exp01_results.json.
    results_payload = {
        "experiment": "exp01_class_weight",
        "question": "Does class_weight='balanced' improve Logistic Regression when all else is identical?",
        "cv_design": {
            "n_splits": CV_N_SPLITS,
            "n_repeats": CV_N_REPEATS,
            "total_folds": CV_N_SPLITS * CV_N_REPEATS,
            "random_state": RANDOM_STATE,
            "training_samples": int(len(x_train_list)),
            "held_out_test_samples_verified_untouched": test_row_count,
        },
        "class_weights_balanced": class_weights,
        "reproduction_check_train_only": {
            "agreement_count": int(agreement_count),
            "total_train_samples": int(len(x_train_list)),
            "agreement_pct": agreement_pct,
            "passed_99pct_threshold": bool(agreement_pct >= 99.0),
        },
        "configuration_summaries": config_summaries,
        "paired_summary": paired_summary,
        "decision_criteria": criteria,
        "verdict_note": "verdict is advisory; no model has been changed",
        "error_analysis_oof_repeat0": error_analysis,
    }
    save_metrics_json(results_payload, EXPERIMENT_DIR / "exp01_results.json")

    # 11. Protected-files post-check.
    manifest_after = save_protected_manifest(manifest_after_path)
    diff_report = compare_manifests(manifest_before, manifest_after)
    print(f"\nPROTECTED FILES UNCHANGED: {diff_report['unchanged']}")
    if not diff_report["unchanged"]:
        print(f"Modified: {diff_report['modified']}")
        print(f"Added: {diff_report['added']}")
        print(f"Removed: {diff_report['removed']}")


if __name__ == "__main__":
    main()
