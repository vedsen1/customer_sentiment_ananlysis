"""Compare VADER and TextBlob scores against the rating-derived labels."""

import sys

import pandas as pd

sys.stdout.reconfigure(encoding="ascii", errors="replace")

from feedback_sentiment.config import (
    LABEL_COLUMN,
    LEXICON_EXAMPLES_PATH,
    LEXICON_METRICS_PATH,
    LEXICON_RESULTS_PATH,
    LIGHT_TEXT_COLUMN,
    NORMALIZED_TEXT_COLUMN,
    RATING_COLUMN,
    REPORTS_FIGURES_DIR,
    REVIEW_ID_COLUMN,
    RANDOM_STATE,
    SENTIMENT_LABELS,
    TEST_SIZE,
    TEXTBLOB_THRESHOLD,
    THRESHOLD_GRID,
    TEXT_COLUMN,
    VADER_THRESHOLD,
)
from feedback_sentiment.data_loader import (
    load_preprocessed_reviews,
    make_train_test_split,
)
from feedback_sentiment.evaluation import (
    compare_agreement,
    evaluate_predictions,
    plot_confusion_matrices,
    plot_metric_comparison,
    plot_scores_by_rating,
    save_metrics_json,
)
from feedback_sentiment.lexicon_sentiment import (
    add_lexicon_scores,
    score_to_label,
)


def _print_metrics_table(
    metrics_by_subset: dict[str, dict[str, dict[str, object]]],
) -> None:
    """Print accuracy, aggregate F1, and class-wise F1 in a compact table."""
    print("Metrics against rating-derived reference labels:")
    print("  subset  method     accuracy  macro_f1  negative_f1  neutral_f1  positive_f1")
    for subset, methods in metrics_by_subset.items():
        for method, metrics in methods.items():
            per_class = metrics["per_class"]
            values = "  ".join(
                f"{per_class[label]['f1']:.4f}" for label in SENTIMENT_LABELS
            )
            print(
                f"  {subset:6s}  {method:9s}  {metrics['accuracy']:.4f}    "
                f"{metrics['macro_f1']:.4f}    {values}"
            )


def _sample_examples(scored: pd.DataFrame) -> pd.DataFrame:
    """Select reproducible examples of inter-method disagreement and shared errors."""
    disagreement = scored.loc[
        scored["vader_label"] != scored["textblob_label"]
    ].sample(frac=1, random_state=RANDOM_STATE).head(15).copy()
    disagreement["example_type"] = "methods_disagree"

    both_wrong = scored.loc[
        (scored["vader_label"] == scored["textblob_label"])
        & (scored["vader_label"] != scored[LABEL_COLUMN])
    ].sample(frac=1, random_state=RANDOM_STATE).head(15).copy()
    both_wrong["example_type"] = "agree_but_both_wrong"

    examples = pd.concat([disagreement, both_wrong], ignore_index=True)
    return examples[
        [
            "example_type",
            REVIEW_ID_COLUMN,
            RATING_COLUMN,
            LABEL_COLUMN,
            "vader_label",
            "textblob_label",
            TEXT_COLUMN,
        ]
    ]


def _print_examples(examples: pd.DataFrame, example_type: str, heading: str) -> None:
    """Print at most three matching full-text examples with a safe preview."""
    print(f"{heading}:")
    matching = examples.loc[examples["example_type"].eq(example_type)].head(3)
    if matching.empty:
        print("  None found.")
        return
    for _, row in matching.iterrows():
        text = str(row[TEXT_COLUMN]).encode("ascii", "replace").decode("ascii")[:200]
        print(
            f"  Rating={row[RATING_COLUMN]} reference={row[LABEL_COLUMN]} "
            f"VADER={row['vader_label']} TextBlob={row['textblob_label']}: {text}"
        )


def main() -> None:
    """Score lexicon methods, evaluate subsets, and write all comparison artifacts."""
    preprocessed = load_preprocessed_reviews()
    scored = add_lexicon_scores(preprocessed)

    results = scored[
        [
            REVIEW_ID_COLUMN,
            RATING_COLUMN,
            LABEL_COLUMN,
            "vader_compound",
            "vader_label",
            "textblob_polarity",
            "textblob_label",
        ]
    ]
    LEXICON_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(LEXICON_RESULTS_PATH, index=False, encoding="utf-8")
    print(f"Saved lexicon results: {LEXICON_RESULTS_PATH}")

    train_df, test_df = make_train_test_split(scored)
    metrics_by_subset = {}
    for subset_name, subset in (("full", scored), ("test", test_df)):
        metrics_by_subset[subset_name] = {
            "VADER": evaluate_predictions(
                subset[LABEL_COLUMN], subset["vader_label"]
            ),
            "TextBlob": evaluate_predictions(
                subset[LABEL_COLUMN], subset["textblob_label"]
            ),
        }
    _print_metrics_table(metrics_by_subset)

    rating_means = {}
    for rating in sorted(scored[RATING_COLUMN].unique()):
        by_rating = scored.loc[scored[RATING_COLUMN].eq(rating)]
        rating_means[str(int(rating))] = {
            "vader_compound": float(by_rating["vader_compound"].mean()),
            "textblob_polarity": float(by_rating["textblob_polarity"].mean()),
            "n_reviews": int(len(by_rating)),
        }
    print("Mean lexicon scores by rating:")
    for rating, values in rating_means.items():
        print(
            f"  Rating {rating}: VADER={values['vader_compound']:.4f}, "
            f"TextBlob={values['textblob_polarity']:.4f}, "
            f"n={values['n_reviews']}"
        )

    agreement = compare_agreement(
        scored["vader_label"], scored["textblob_label"]
    )
    print(
        "VADER/TextBlob agreement on full dataset: "
        f"rate={agreement['agreement_rate']:.4f}, "
        f"Cohen's kappa={agreement['cohens_kappa']:.4f}"
    )
    print(f"Agreement crosstab: {agreement['crosstab']}")

    threshold_sensitivity = {}
    # Tune-point exploration stays on train data so the test split remains untouched.
    for threshold in THRESHOLD_GRID:
        threshold_sensitivity[str(threshold)] = {}
        for method, score_column in (
            ("VADER", "vader_compound"),
            ("TextBlob", "textblob_polarity"),
        ):
            labels = train_df[score_column].map(
                lambda score: score_to_label(float(score), threshold)
            )
            metrics = evaluate_predictions(train_df[LABEL_COLUMN], labels)
            threshold_sensitivity[str(threshold)][method] = {
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
            }
    print("Threshold sensitivity on train split (informational):")
    for threshold, methods in threshold_sensitivity.items():
        print(
            f"  threshold={threshold}: "
            + ", ".join(
                f"{method} accuracy={values['accuracy']:.4f} "
                f"macro_f1={values['macro_f1']:.4f}"
                for method, values in methods.items()
            )
        )

    input_text_comparison = {}
    for text_kind, text_column in (
        ("light", LIGHT_TEXT_COLUMN),
        ("normalized", NORMALIZED_TEXT_COLUMN),
    ):
        rescored_test = add_lexicon_scores(test_df, text_column=text_column)
        input_text_comparison[text_kind] = {
            "VADER_macro_f1": evaluate_predictions(
                rescored_test[LABEL_COLUMN], rescored_test["vader_label"]
            )["macro_f1"],
            "TextBlob_macro_f1": evaluate_predictions(
                rescored_test[LABEL_COLUMN], rescored_test["textblob_label"]
            )["macro_f1"],
        }
    print("Input text comparison on test split (macro-F1):")
    for text_kind, values in input_text_comparison.items():
        print(
            f"  {text_kind}: VADER={values['VADER_macro_f1']:.4f}, "
            f"TextBlob={values['TextBlob_macro_f1']:.4f}"
        )

    examples = _sample_examples(scored)
    LEXICON_EXAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    examples.to_csv(LEXICON_EXAMPLES_PATH, index=False, encoding="utf-8")
    print(
        f"Saved disagreement examples ({len(examples)} rows): "
        f"{LEXICON_EXAMPLES_PATH}"
    )
    _print_examples(examples, "methods_disagree", "Method disagreement examples")
    _print_examples(
        examples, "agree_but_both_wrong", "Both methods agree but differ from reference"
    )

    REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    confusion_path = REPORTS_FIGURES_DIR / "lexicon_confusion_matrices.png"
    plot_confusion_matrices(
        {
            method: metrics["confusion_matrix"]
            for method, metrics in metrics_by_subset["test"].items()
        },
        confusion_path,
    )
    score_path = REPORTS_FIGURES_DIR / "lexicon_score_by_rating.png"
    plot_scores_by_rating(
        scored,
        {
            "VADER compound": "vader_compound",
            "TextBlob polarity": "textblob_polarity",
        },
        score_path,
    )
    comparison_path = REPORTS_FIGURES_DIR / "lexicon_method_comparison.png"
    plot_metric_comparison(metrics_by_subset["test"], comparison_path)
    print(f"Saved figure: {confusion_path}")
    print(f"Saved figure: {score_path}")
    print(f"Saved figure: {comparison_path}")

    metrics_output = {
        "thresholds": {
            "vader_default": VADER_THRESHOLD,
            "textblob_default": TEXTBLOB_THRESHOLD,
            "threshold_grid": THRESHOLD_GRID,
            "note": (
                "0.05 follows the VADER authors' convention and is reused for "
                "TextBlob for comparability; it is not tuned."
            ),
        },
        "split": {
            "test_size": TEST_SIZE,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "random_state": RANDOM_STATE,
            "stratified": True,
        },
        "metrics_by_subset": metrics_by_subset,
        "mean_score_by_rating": rating_means,
        "vader_textblob_agreement": agreement,
        "threshold_sensitivity_train": threshold_sensitivity,
        "input_text_comparison_test": input_text_comparison,
        "examples": {
            "methods_disagree": int(
                examples["example_type"].eq("methods_disagree").sum()
            ),
            "agree_but_both_wrong": int(
                examples["example_type"].eq("agree_but_both_wrong").sum()
            ),
        },
    }
    save_metrics_json(metrics_output, LEXICON_METRICS_PATH)
    print(f"Saved lexicon metrics: {LEXICON_METRICS_PATH}")
    print(
        "These metrics measure agreement with star-rating labels, "
        "which are a proxy for sentiment."
    )


if __name__ == "__main__":
    main()
