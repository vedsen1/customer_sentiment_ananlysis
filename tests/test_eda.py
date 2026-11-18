"""Tests for the Phase 2 EDA summary, label-noise examples, and figures."""

import pandas as pd

from feedback_sentiment.config import (
    CLASS_COLUMN,
    DEPARTMENT_COLUMN,
    LABEL_COLUMN,
    RATING_COLUMN,
    RECOMMENDED_COLUMN,
    SENTIMENT_LABELS,
    TEXT_COLUMN,
)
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


def make_eda_reviews():
    """Return small deterministic data covering every sentiment and label-noise case."""
    return pd.DataFrame(
        {
            TEXT_COLUMN: [
                "one two",
                "one two three",
                "four five six seven",
                "one",
                "two three",
                "four five",
            ],
            RATING_COLUMN: [1, 2, 3, 4, 5, 5],
            LABEL_COLUMN: [
                "negative",
                "negative",
                "neutral",
                "positive",
                "positive",
                "positive",
            ],
            DEPARTMENT_COLUMN: ["A", "A", "B", "B", "B", "A"],
            CLASS_COLUMN: ["Dress", "Dress", "Top", "Top", "Dress", "Dress"],
            RECOMMENDED_COLUMN: [1, 0, 1, 0, 1, 1],
        }
    )


def test_compute_eda_summary_returns_correct_counts_and_statistics():
    summary = compute_eda_summary(make_eda_reviews())

    assert summary["n_rows"] == 6
    assert summary["rating_counts"] == {"1": 1, "2": 1, "3": 1, "4": 1, "5": 2}
    assert summary["sentiment_counts"] == {
        "negative": 2,
        "neutral": 1,
        "positive": 3,
    }
    assert sum(summary["sentiment_percentages"].values()) == 100
    assert summary["imbalance_ratio"] == 3
    assert summary["word_count"]["overall"]["mean"] == 7 / 3
    assert summary["reviews_under_5_words"] == 6
    assert summary["department_counts"] == {"A": 3, "B": 3}
    assert summary["recommended_rate_by_sentiment"]["positive"] == 2 / 3


def test_find_label_noise_examples_returns_only_the_two_target_groups():
    examples = find_label_noise_examples(make_eda_reviews(), n_per_group=5)

    assert len(examples) == 2
    assert set(
        zip(examples[LABEL_COLUMN], examples[RECOMMENDED_COLUMN])
    ) == {("positive", 0), ("negative", 1)}


def test_each_eda_plot_saves_a_nonempty_png(tmp_path):
    df = make_eda_reviews()
    plots = [
        ("rating.png", plot_rating_distribution, (df,)),
        ("sentiment.png", plot_sentiment_distribution, (df,)),
        ("word-count.png", plot_word_count_by_sentiment, (df,)),
        ("department.png", plot_sentiment_by_department, (df,)),
        ("class.png", plot_negative_share_by_class, (df,)),
        ("recommended.png", plot_recommended_vs_sentiment, (df,)),
    ]

    for filename, plot_function, arguments in plots:
        output_path = tmp_path / filename
        if plot_function is plot_negative_share_by_class:
            plot_function(*arguments, output_path, min_reviews=1)
        else:
            plot_function(*arguments, output_path)
        assert output_path.is_file()
        assert output_path.stat().st_size > 0
