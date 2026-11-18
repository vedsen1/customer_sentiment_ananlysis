"""Generate Phase 2 summary statistics, label-noise examples, and figures."""

import json
import sys
from typing import Any

sys.stdout.reconfigure(encoding="ascii", errors="replace")

from feedback_sentiment.config import (
    EDA_SUMMARY_PATH,
    LABEL_COLUMN,
    LABEL_NOISE_EXAMPLES_PATH,
    RATING_COLUMN,
    RECOMMENDED_COLUMN,
    REPORTS_FIGURES_DIR,
    TEXT_COLUMN,
)
from feedback_sentiment.data_loader import load_clean_reviews
from feedback_sentiment.eda import (
    compute_eda_summary,
    find_label_noise_examples,
    plot_negative_share_by_class,
    plot_rating_distribution,
    plot_recommended_vs_sentiment,
    plot_sentiment_by_department,
    plot_sentiment_distribution,
    plot_word_count_by_sentiment,
)


def _ascii_preview(text: Any, limit: int = 200) -> str:
    """Make review examples printable in legacy consoles and keep them brief."""
    return str(text).encode("ascii", errors="replace").decode("ascii")[:limit]


def main() -> None:
    """Load cleaned reviews and write all requested EDA artifacts."""
    df = load_clean_reviews()
    summary = compute_eda_summary(df)

    print(f"Rows: {summary['n_rows']}")
    print("Sentiment counts and percentages:")
    for label, count in summary["sentiment_counts"].items():
        percentage = summary["sentiment_percentages"][label]
        print(f"  {label}: {count} ({percentage:.2f}%)")
    print(f"Imbalance ratio: {summary['imbalance_ratio']}")
    print(f"Word count statistics: {summary['word_count']}")
    print(f"Reviews under 5 words: {summary['reviews_under_5_words']}")
    print(f"Top departments: {list(summary['department_counts'].items())[:10]}")
    print(f"Top classes: {list(summary['top_10_class_counts'].items())}")
    print(
        "Recommended rate by sentiment: "
        f"{summary['recommended_rate_by_sentiment']}"
    )

    EDA_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EDA_SUMMARY_PATH.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, ensure_ascii=True)
        summary_file.write("\n")
    print(f"Saved EDA summary: {EDA_SUMMARY_PATH}")

    figure_paths = {
        "rating_distribution.png": plot_rating_distribution,
        "sentiment_distribution.png": plot_sentiment_distribution,
        "word_count_by_sentiment.png": plot_word_count_by_sentiment,
        "sentiment_by_department.png": plot_sentiment_by_department,
        "negative_share_by_class.png": plot_negative_share_by_class,
        "recommended_vs_sentiment.png": plot_recommended_vs_sentiment,
    }
    REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for filename, plot_function in figure_paths.items():
        output_path = REPORTS_FIGURES_DIR / filename
        plot_function(df, output_path)
        print(f"Saved figure: {output_path}")

    noise_examples = find_label_noise_examples(df)
    LABEL_NOISE_EXAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    noise_examples.to_csv(
        LABEL_NOISE_EXAMPLES_PATH, index=False, encoding="utf-8"
    )
    print(f"Saved label-noise examples: {LABEL_NOISE_EXAMPLES_PATH}")

    groups = (
        ("Positive rating, not recommended", "positive", [4, 5], 0),
        ("Negative rating, recommended", "negative", [1, 2], 1),
    )
    for title, label, ratings, recommended in groups:
        group = noise_examples.loc[
            noise_examples[LABEL_COLUMN].eq(label)
            & noise_examples[RATING_COLUMN].isin(ratings)
            & noise_examples[RECOMMENDED_COLUMN].eq(recommended)
        ].head(3)
        print(f"{title} examples:")
        if group.empty:
            print("  None found.")
        for _, row in group.iterrows():
            print(
                f"  Rating={row[RATING_COLUMN]}, "
                f"Recommended={row[RECOMMENDED_COLUMN]}: "
                f"{_ascii_preview(row[TEXT_COLUMN])}"
            )


if __name__ == "__main__":
    main()
