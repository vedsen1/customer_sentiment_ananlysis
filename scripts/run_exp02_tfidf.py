"""Phase 8 Experiment 2: controlled TF-IDF parameter evaluation."""

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="ascii", errors="replace")

from feedback_sentiment.config import (
    CV_N_REPEATS,
    CV_N_SPLITS,
    EXP02_DIR,
    LABEL_COLUMN,
    MAX_POSITIVE_F1_DROP,
    MIN_FOLD_WINS,
    MIN_MACRO_F1_GAIN,
    MODEL_TEXT_COLUMN,
    RANDOM_STATE,
    REVIEW_ID_COLUMN,
    SENTIMENT_COLORS,
    SENTIMENT_LABELS,
    TEST_SIZE,
)
from feedback_sentiment.data_loader import load_preprocessed_reviews
from feedback_sentiment.evaluation import save_metrics_json
from feedback_sentiment.experiments import (
    audit_train_test_text_overlap,
    build_combined_tfidf_config,
    build_tfidf_lr_pipeline,
    compare_manifests,
    evaluate_decision_criteria,
    generate_exp02_tfidf_configs,
    run_cv_experiment,
    save_protected_manifest,
    summarize_cv_configuration,
    summarize_paired,
)
from feedback_sentiment.models import prepare_model_split


def _config_to_jsonable(cfg: dict[str, Any]) -> dict[str, Any]:
    """Convert tuple values in a config dict to JSON-friendly lists."""
    out = dict(cfg)
    out["ngram_range"] = list(cfg["ngram_range"])
    return out


def _plot_macro_f1_by_config(
    summaries: dict[str, dict[str, dict[str, float]]],
    config_order: list[str],
    best_name: str,
    output_path: Path,
) -> Path:
    """Plot mean macro-F1 (+/- std) across all investigated TF-IDF configs."""
    means = [summaries[name]["macro_f1"]["mean"] for name in config_order]
    stds = [summaries[name]["macro_f1"]["std"] for name in config_order]
    colors = []
    for name in config_order:
        if name == "orig_lr_baseline":
            colors.append("#7f7f7f")
        elif name == "balanced_lr_baseline":
            colors.append("#4472c4")
        elif name == best_name:
            colors.append("#2ca02c")
        else:
            colors.append("#ed7d31")

    y_pos = np.arange(len(config_order))
    fig, ax = plt.subplots(figsize=(10, max(5, 0.45 * len(config_order))))
    bars = ax.barh(y_pos, means, xerr=stds, capsize=3, color=colors, alpha=0.9)
    ax.axvline(
        summaries["balanced_lr_baseline"]["macro_f1"]["mean"],
        color="#4472c4",
        linestyle="--",
        linewidth=1.2,
        label="balanced_lr_baseline",
    )
    ax.axvline(
        summaries["orig_lr_baseline"]["macro_f1"]["mean"],
        color="#7f7f7f",
        linestyle=":",
        linewidth=1.2,
        label="orig_lr_baseline",
    )
    for bar, mean_val in zip(bars, means):
        ax.text(
            mean_val + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{mean_val:.4f}",
            va="center",
            fontsize=8,
        )
    ax.set(
        title="Exp 02: Training CV Macro-F1 Across TF-IDF Configurations (5x3)",
        xlabel="Macro F1 (mean +/- std)",
        yticks=y_pos,
        yticklabels=config_order,
        xlim=(0.45, max(means) + 0.06),
    )
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_per_class_f1_top_configs(
    summaries: dict[str, dict[str, dict[str, float]]],
    best_name: str,
    output_path: Path,
) -> Path:
    """Compare per-class F1 for orig baseline, balanced baseline, and best TF-IDF."""
    selected = ["orig_lr_baseline", "balanced_lr_baseline"]
    if best_name not in selected:
        selected.append(best_name)

    x = np.arange(len(SENTIMENT_LABELS))
    width = 0.25 if len(selected) == 3 else 0.35
    palette = ["#7f7f7f", "#4472c4", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for idx, name in enumerate(selected):
        means = [summaries[name][f"{label}_f1"]["mean"] for label in SENTIMENT_LABELS]
        stds = [summaries[name][f"{label}_f1"]["std"] for label in SENTIMENT_LABELS]
        offset = (idx - (len(selected) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=name,
            color=palette[idx % len(palette)],
        )
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)

    ax.set(
        title="Exp 02: Per-Class F1 Comparison (Baselines vs Best TF-IDF)",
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


def _plot_vocab_and_fit_time(
    vocab_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot mean fold vocabulary size and mean fold fit time per configuration."""
    names = vocab_df["configuration"].tolist()
    vocabs = vocab_df["vocab_mean"].tolist()
    times = vocab_df["fit_time_mean_s"].tolist()
    y_pos = np.arange(len(names))

    fig, axes = plt.subplots(1, 2, figsize=(13, max(5, 0.42 * len(names))), sharey=True)
    axes[0].barh(y_pos, vocabs, color="#4472c4", alpha=0.88)
    axes[0].set(title="Mean Fold Vocabulary Size", xlabel="Unique features")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names)
    axes[0].invert_yaxis()

    axes[1].barh(y_pos, times, color="#ed7d31", alpha=0.88)
    axes[1].set(title="Mean Fold Fit Time (s)", xlabel="Seconds per fold")

    fig.suptitle("Exp 02: TF-IDF Vocabulary Size and Fit Time by Configuration")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_paired_macro_f1_diffs(
    paired_vs_balanced: dict[str, Any],
    candidate_names: list[str],
    output_path: Path,
) -> Path:
    """Plot paired macro-F1 difference vs balanced_lr_baseline for TF-IDF variants."""
    means = [
        paired_vs_balanced[name]["metrics"]["macro_f1"]["paired_diff_b_minus_a"]["mean"]
        for name in candidate_names
    ]
    stds = [
        paired_vs_balanced[name]["metrics"]["macro_f1"]["paired_diff_b_minus_a"]["std"]
        for name in candidate_names
    ]
    wins = [
        paired_vs_balanced[name]["metrics"]["macro_f1"]["paired_diff_b_minus_a"]["wins"]
        for name in candidate_names
    ]
    colors = [
        SENTIMENT_COLORS["positive"] if m > 0 else SENTIMENT_COLORS["negative"]
        for m in means
    ]
    y_pos = np.arange(len(candidate_names))
    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.45 * len(candidate_names))))
    bars = ax.barh(y_pos, means, xerr=stds, capsize=3, color=colors, alpha=0.85)
    ax.axvline(0.0, color="black", linewidth=1.0)
    for bar, mean_val, win_count in zip(bars, means, wins):
        x_text = mean_val + 0.002 if mean_val >= 0 else mean_val - 0.002
        ha = "left" if mean_val >= 0 else "right"
        ax.text(
            x_text,
            bar.get_y() + bar.get_height() / 2,
            f"{mean_val:+.4f} ({win_count}/15)",
            va="center",
            ha=ha,
            fontsize=8,
        )
    ax.set(
        title="Exp 02: Paired Macro-F1 Difference vs balanced_lr_baseline",
        xlabel="Macro-F1 difference (candidate minus balanced_lr_baseline)",
        yticks=y_pos,
        yticklabels=candidate_names,
        xlim=(min(means) - 0.02, max(means) + 0.025),
    )
    ax.invert_yaxis()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    """Run Phase 8 Experiment 2 with strict test-set isolation."""
    EXP02_DIR.mkdir(parents=True, exist_ok=True)
    manifest_before_path = EXP02_DIR / "protected_files_manifest_before.json"
    manifest_after_path = EXP02_DIR / "protected_files_manifest_after.json"
    manifest_before = save_protected_manifest(manifest_before_path)

    # 1. Load preprocessed data and run duplicate-text metadata audit (no scoring).
    dataset = load_preprocessed_reviews()
    duplicate_audit = audit_train_test_text_overlap(
        dataset,
        text_column=MODEL_TEXT_COLUMN,
        target_column=LABEL_COLUMN,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    save_metrics_json(duplicate_audit, EXP02_DIR / "exp02_duplicate_audit.json")

    # 2. Recreate exact Phase 5 split and immediately isolate training data only.
    train_text, test_text, train_labels, _ = prepare_model_split(
        dataset,
        text_column=MODEL_TEXT_COLUMN,
        target_column=LABEL_COLUMN,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_rows = dataset.loc[train_text.index]
    test_rows_meta = dataset.loc[test_text.index, [REVIEW_ID_COLUMN, LABEL_COLUMN]]
    test_row_count = int(len(test_rows_meta))
    train_ids = set(train_rows[REVIEW_ID_COLUMN].tolist())
    test_ids = set(test_rows_meta[REVIEW_ID_COLUMN].tolist())
    assert train_ids.isdisjoint(test_ids), "Train/test review_ids overlap!"
    del test_text, test_rows_meta, test_ids

    x_train_list = train_text.tolist()
    y_train_list = train_labels.tolist()

    print(
        f"Training rows: {len(x_train_list)} | "
        f"Held-out test rows verified untouched: {test_row_count} "
        "(review_id disjoint=True)"
    )
    print(
        "Duplicate-text audit: "
        f"cross-split normalized overlaps={duplicate_audit['cross_split_overlapping_normalized_texts']}, "
        f"test_rows_in_overlap={duplicate_audit['test_rows_in_overlap']} "
        f"({duplicate_audit['test_overlap_share_pct']:.4f}%), "
        f"within_train_extra_rows={duplicate_audit['within_train_duplicate_normalized_extra_rows']}"
    )

    # 3. Stage 1: Controlled OFAT TF-IDF configurations + two baselines.
    stage1_configs = generate_exp02_tfidf_configs()
    stage1_pipelines = {
        cfg["name"]: build_tfidf_lr_pipeline(
            class_weight=cfg["class_weight"],
            ngram_range=cfg["ngram_range"],
            min_df=cfg["min_df"],
            max_df=cfg["max_df"],
            max_features=cfg["max_features"],
            sublinear_tf=cfg["sublinear_tf"],
            random_state=RANDOM_STATE,
        )
        for cfg in stage1_configs
    }
    cv_results = run_cv_experiment(
        pipelines=stage1_pipelines,
        texts=x_train_list,
        labels=y_train_list,
        n_splits=CV_N_SPLITS,
        n_repeats=CV_N_REPEATS,
        random_state=RANDOM_STATE,
    )

    all_configs = list(stage1_configs)
    summaries = {
        cfg["name"]: summarize_cv_configuration(cv_results, cfg["name"])
        for cfg in stage1_configs
    }

    # 4. Stage 2: Combine Stage 1 per-factor winners if >= 2 factors improve.
    combined_cfg = build_combined_tfidf_config(summaries, stage1_configs)
    if combined_cfg is not None:
        print(f"\nStage 2: testing combined OFAT winner -> {combined_cfg}")
        combined_pipe = build_tfidf_lr_pipeline(
            class_weight=combined_cfg["class_weight"],
            ngram_range=combined_cfg["ngram_range"],
            min_df=combined_cfg["min_df"],
            max_df=combined_cfg["max_df"],
            max_features=combined_cfg["max_features"],
            sublinear_tf=combined_cfg["sublinear_tf"],
            random_state=RANDOM_STATE,
        )
        stage2_results = run_cv_experiment(
            pipelines={combined_cfg["name"]: combined_pipe},
            texts=x_train_list,
            labels=y_train_list,
            n_splits=CV_N_SPLITS,
            n_repeats=CV_N_REPEATS,
            random_state=RANDOM_STATE,
        )
        assert stage2_results["folds"] == cv_results["folds"], "Paired fold mismatch!"
        cv_results["models"][combined_cfg["name"]] = stage2_results["models"][
            combined_cfg["name"]
        ]
        all_configs.append(combined_cfg)
        summaries[combined_cfg["name"]] = summarize_cv_configuration(
            cv_results, combined_cfg["name"]
        )
    else:
        print("\nStage 2: fewer than 2 individual factors improved; skipping combined run.")

    config_order = [cfg["name"] for cfg in all_configs]

    # 5. Print compact summary table.
    print("\n=== EXP 02 CV SUMMARY (15 folds: 5x3 stratified, train only) ===")
    header = (
        f"{'Configuration':<22} {'Macro-F1':>13} {'Acc':>13} {'Wtd-F1':>13} "
        f"{'Neg-F1':>13} {'Neu-F1':>13} {'Pos-F1':>13} {'Vocab':>8} {'Fit(s)':>7}"
    )
    print(header)
    print("-" * len(header))
    for name in config_order:
        s = summaries[name]
        print(
            f"{name:<22} "
            f"{s['macro_f1']['mean']:.4f}+/-{s['macro_f1']['std']:.3f} "
            f"{s['accuracy']['mean']:.4f}+/-{s['accuracy']['std']:.3f} "
            f"{s['weighted_f1']['mean']:.4f}+/-{s['weighted_f1']['std']:.3f} "
            f"{s['negative_f1']['mean']:.4f}+/-{s['negative_f1']['std']:.3f} "
            f"{s['neutral_f1']['mean']:.4f}+/-{s['neutral_f1']['std']:.3f} "
            f"{s['positive_f1']['mean']:.4f}+/-{s['positive_f1']['std']:.3f} "
            f"{s['vocabulary_size']['mean']:>8.0f} "
            f"{s['fit_time_seconds']['mean']:>7.2f}"
        )

    # 6. Paired comparisons against BOTH orig_lr_baseline and balanced_lr_baseline.
    paired_vs_orig: dict[str, Any] = {}
    paired_vs_balanced: dict[str, Any] = {}
    criteria_vs_balanced: dict[str, Any] = {}
    criteria_vs_orig: dict[str, Any] = {}

    for name in config_order:
        if name != "orig_lr_baseline":
            p_orig = summarize_paired(cv_results, "orig_lr_baseline", name)
            paired_vs_orig[name] = p_orig
            criteria_vs_orig[name] = evaluate_decision_criteria(
                p_orig,
                min_macro_f1_gain=MIN_MACRO_F1_GAIN,
                min_fold_wins=MIN_FOLD_WINS,
                max_positive_f1_drop=MAX_POSITIVE_F1_DROP,
            )
        if name not in ("orig_lr_baseline", "balanced_lr_baseline"):
            p_bal = summarize_paired(cv_results, "balanced_lr_baseline", name)
            paired_vs_balanced[name] = p_bal
            criteria_vs_balanced[name] = evaluate_decision_criteria(
                p_bal,
                min_macro_f1_gain=MIN_MACRO_F1_GAIN,
                min_fold_wins=MIN_FOLD_WINS,
                max_positive_f1_drop=MAX_POSITIVE_F1_DROP,
            )

    candidate_names = [
        name
        for name in config_order
        if name not in ("orig_lr_baseline", "balanced_lr_baseline")
    ]
    best_by_macro_f1 = max(
        [name for name in config_order if name != "orig_lr_baseline"],
        key=lambda name: summaries[name]["macro_f1"]["mean"],
    )
    best_tfidf_candidate = max(
        candidate_names,
        key=lambda name: summaries[name]["macro_f1"]["mean"],
    )

    print("\n=== PAIRED DIFFS VS balanced_lr_baseline (Macro-F1 & Pos-F1) ===")
    for name in candidate_names:
        m_diff = paired_vs_balanced[name]["metrics"]["macro_f1"]["paired_diff_b_minus_a"]
        p_diff = paired_vs_balanced[name]["metrics"]["positive_f1"]["paired_diff_b_minus_a"]
        crit = criteria_vs_balanced[name]
        print(
            f"  {name:<22}: dMacro={m_diff['mean']:+.4f} "
            f"(wins={m_diff['wins']}/15, min={m_diff['min']:+.4f}, max={m_diff['max']:+.4f}) | "
            f"dPos={p_diff['mean']:+.4f} | "
            f"strict_criteria={'PASS' if crit['all_passed'] else 'FAIL'}"
        )

    print(
        f"\nBest overall config by CV macro-F1: {best_by_macro_f1} "
        f"({summaries[best_by_macro_f1]['macro_f1']['mean']:.4f})"
    )
    print(
        f"Best non-reference TF-IDF variant: {best_tfidf_candidate} "
        f"({summaries[best_tfidf_candidate]['macro_f1']['mean']:.4f})"
    )
    print("Verdict is advisory; no saved model has been modified.")

    # 7. Save fold metrics CSV, vocabulary stats CSV, paired comparisons, and JSONs.
    fold_rows = []
    for cfg in all_configs:
        name = cfg["name"]
        for rec in cv_results["models"][name]["fold_records"]:
            row = {
                "configuration": name,
                "varied_factor": cfg["varied_factor"],
                "class_weight": str(cfg["class_weight"]),
                "ngram_range": str(list(cfg["ngram_range"])),
                "min_df": cfg["min_df"],
                "max_df": cfg["max_df"],
                "max_features": cfg["max_features"],
                "sublinear_tf": cfg["sublinear_tf"],
                "fold_index": rec["fold_index"],
                "repeat": rec["repeat"],
                "split": rec["split"],
                "accuracy": rec["accuracy"],
                "macro_f1": rec["macro_f1"],
                "weighted_f1": rec["weighted_f1"],
                "vocabulary_size": rec["vocabulary_size"],
                "fit_time_seconds": rec["fit_time_seconds"],
            }
            for label in SENTIMENT_LABELS:
                row[f"{label}_precision"] = rec["per_class"][label]["precision"]
                row[f"{label}_recall"] = rec["per_class"][label]["recall"]
                row[f"{label}_f1"] = rec["per_class"][label]["f1"]
            fold_rows.append(row)
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(EXP02_DIR / "exp02_fold_metrics.csv", index=False, encoding="utf-8")

    vocab_rows = []
    for cfg in all_configs:
        name = cfg["name"]
        sub = fold_df.loc[fold_df["configuration"].eq(name)]
        vocab_rows.append(
            {
                "configuration": name,
                "varied_factor": cfg["varied_factor"],
                "ngram_range": str(list(cfg["ngram_range"])),
                "min_df": cfg["min_df"],
                "max_df": cfg["max_df"],
                "max_features": cfg["max_features"],
                "sublinear_tf": cfg["sublinear_tf"],
                "vocab_mean": float(sub["vocabulary_size"].mean()),
                "vocab_std": float(sub["vocabulary_size"].std(ddof=1)),
                "vocab_min": int(sub["vocabulary_size"].min()),
                "vocab_max": int(sub["vocabulary_size"].max()),
                "fit_time_mean_s": float(sub["fit_time_seconds"].mean()),
                "fit_time_std_s": float(sub["fit_time_seconds"].std(ddof=1)),
            }
        )
    vocab_df = pd.DataFrame(vocab_rows)
    vocab_df.to_csv(
        EXP02_DIR / "exp02_vocabulary_stats.csv", index=False, encoding="utf-8"
    )

    save_metrics_json(
        {
            "cv_design": {
                "n_splits": CV_N_SPLITS,
                "n_repeats": CV_N_REPEATS,
                "total_folds": CV_N_SPLITS * CV_N_REPEATS,
                "random_state": RANDOM_STATE,
                "text_column": MODEL_TEXT_COLUMN,
                "target_column": LABEL_COLUMN,
            },
            "configurations": [_config_to_jsonable(cfg) for cfg in all_configs],
        },
        EXP02_DIR / "exp02_configurations.json",
    )
    save_metrics_json(
        {
            "paired_vs_orig_lr_baseline": paired_vs_orig,
            "paired_vs_balanced_lr_baseline": paired_vs_balanced,
            "decision_criteria_vs_orig_lr_baseline": criteria_vs_orig,
            "decision_criteria_vs_balanced_lr_baseline": criteria_vs_balanced,
        },
        EXP02_DIR / "exp02_paired_comparisons.json",
    )

    # 8. Generate figures.
    _plot_macro_f1_by_config(
        summaries,
        config_order,
        best_by_macro_f1,
        EXP02_DIR / "exp02_macro_f1_by_config.png",
    )
    _plot_per_class_f1_top_configs(
        summaries,
        best_tfidf_candidate,
        EXP02_DIR / "exp02_per_class_f1_top_configs.png",
    )
    _plot_vocab_and_fit_time(
        vocab_df,
        EXP02_DIR / "exp02_vocab_and_fit_time.png",
    )
    _plot_paired_macro_f1_diffs(
        paired_vs_balanced,
        candidate_names,
        EXP02_DIR / "exp02_paired_macro_f1_wins.png",
    )

    # 9. Consolidated summary JSON.
    results_payload = {
        "experiment": "exp02_tfidf",
        "question": (
            "Do TF-IDF parameter changes improve Logistic Regression macro-F1 "
            "over orig_lr_baseline and balanced_lr_baseline without unacceptable "
            "positive-F1 loss?"
        ),
        "cv_design": {
            "n_splits": CV_N_SPLITS,
            "n_repeats": CV_N_REPEATS,
            "total_folds": CV_N_SPLITS * CV_N_REPEATS,
            "random_state": RANDOM_STATE,
            "training_samples": int(len(x_train_list)),
            "held_out_test_samples_verified_untouched": test_row_count,
        },
        "configurations": [_config_to_jsonable(cfg) for cfg in all_configs],
        "configuration_summaries": summaries,
        "best_configuration_overall_by_macro_f1": best_by_macro_f1,
        "best_non_reference_tfidf_variant": best_tfidf_candidate,
        "decision_criteria_thresholds": {
            "min_macro_f1_gain": MIN_MACRO_F1_GAIN,
            "min_fold_wins": MIN_FOLD_WINS,
            "max_positive_f1_drop": MAX_POSITIVE_F1_DROP,
        },
        "decision_criteria_vs_balanced_lr_baseline": criteria_vs_balanced,
        "decision_criteria_vs_orig_lr_baseline": criteria_vs_orig,
        "duplicate_text_audit": duplicate_audit,
        "verdict_note": "advisory only; no saved model has been modified",
    }
    save_metrics_json(results_payload, EXP02_DIR / "exp02_results.json")

    # 10. Protected-files post-check.
    manifest_after = save_protected_manifest(manifest_after_path)
    diff_report = compare_manifests(manifest_before, manifest_after)
    print(f"\nPROTECTED FILES UNCHANGED: {diff_report['unchanged']}")
    if not diff_report["unchanged"]:
        print(f"Modified: {diff_report['modified']}")
        print(f"Added: {diff_report['added']}")
        print(f"Removed: {diff_report['removed']}")


if __name__ == "__main__":
    main()
