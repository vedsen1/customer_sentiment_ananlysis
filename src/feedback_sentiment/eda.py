"""Exploratory summaries and figures for cleaned customer reviews."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from feedback_sentiment.config import (
    CLASS_COLUMN,
    DEPARTMENT_COLUMN,
    LABEL_COLUMN,
    RANDOM_STATE,
    RATING_COLUMN,
    RATING_TO_SENTIMENT,
    RECOMMENDED_COLUMN,
    SENTIMENT_COLORS,
    SENTIMENT_LABELS,
    TEXT_COLUMN,
    UNKNOWN_CATEGORY,
)


def _word_counts(df: pd.DataFrame) -> pd.Series:
    """Count whitespace-separated words without altering stored review text."""
    return df[TEXT_COLUMN].fillna("").astype(str).str.split().str.len()


def _word_count_statistics(word_counts: pd.Series) -> dict[str, float | int | None]:
    """Summarize word counts while converting NumPy values to JSON-safe scalars."""
    if word_counts.empty:
        return {"mean": None, "median": None, "p95": None, "max": None}
    return {
        "mean": float(word_counts.mean()),
        "median": float(word_counts.median()),
        "p95": float(word_counts.quantile(0.95)),
        "max": int(word_counts.max()),
    }


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute reproducible counts, class balance, word lengths, and rates."""
    rating_counts = {
        str(rating): int((df[RATING_COLUMN] == rating).sum())
        for rating in sorted(RATING_TO_SENTIMENT)
    }
    sentiment_counts = {
        label: int((df[LABEL_COLUMN] == label).sum()) for label in SENTIMENT_LABELS
    }
    n_rows = len(df)
    sentiment_percentages = {
        label: (count / n_rows * 100 if n_rows else 0.0)
        for label, count in sentiment_counts.items()
    }
    nonzero_counts = [count for count in sentiment_counts.values() if count > 0]
    imbalance_ratio = (
        float(max(nonzero_counts) / min(nonzero_counts))
        if len(nonzero_counts) == len(SENTIMENT_LABELS)
        else None
    )

    all_word_counts = _word_counts(df)
    word_count_by_sentiment = {}
    for label in SENTIMENT_LABELS:
        word_count_by_sentiment[label] = _word_count_statistics(
            all_word_counts.loc[df[LABEL_COLUMN] == label]
        )

    department_counts = (
        df[DEPARTMENT_COLUMN]
        .fillna(UNKNOWN_CATEGORY)
        .astype(str)
        .value_counts()
        .sort_values(ascending=False)
    )
    class_counts = (
        df[CLASS_COLUMN]
        .fillna(UNKNOWN_CATEGORY)
        .astype(str)
        .value_counts()
        .sort_values(ascending=False)
    )
    recommended_rates = {}
    for label in SENTIMENT_LABELS:
        values = pd.to_numeric(
            df.loc[df[LABEL_COLUMN] == label, RECOMMENDED_COLUMN], errors="coerce"
        ).dropna()
        recommended_rates[label] = float(values.mean()) if not values.empty else None

    return {
        "n_rows": int(n_rows),
        "rating_counts": rating_counts,
        "sentiment_counts": sentiment_counts,
        "sentiment_percentages": sentiment_percentages,
        "imbalance_ratio": imbalance_ratio,
        "word_count": {
            "overall": _word_count_statistics(all_word_counts),
            "per_sentiment": word_count_by_sentiment,
        },
        "reviews_under_5_words": int((all_word_counts < 5).sum()),
        "department_counts": {
            str(name): int(count) for name, count in department_counts.items()
        },
        "top_10_class_counts": {
            str(name): int(count) for name, count in class_counts.head(10).items()
        },
        "recommended_rate_by_sentiment": recommended_rates,
    }


def find_label_noise_examples(
    df: pd.DataFrame, n_per_group: int = 5
) -> pd.DataFrame:
    """Sample rating/recommendation disagreements to illustrate proxy-label noise."""
    positive_disagreements = df.loc[
        df[LABEL_COLUMN].eq("positive")
        & df[RATING_COLUMN].isin([4, 5])
        & df[RECOMMENDED_COLUMN].eq(0)
    ]
    negative_disagreements = df.loc[
        df[LABEL_COLUMN].eq("negative")
        & df[RATING_COLUMN].isin([1, 2])
        & df[RECOMMENDED_COLUMN].eq(1)
    ]

    # Use a fixed seed so report examples do not change between runs.
    samples = []
    for group in (positive_disagreements, negative_disagreements):
        if not group.empty and n_per_group > 0:
            samples.append(
                group.sample(
                    n=min(n_per_group, len(group)), random_state=RANDOM_STATE
                )
            )
    if not samples:
        return df.iloc[0:0].copy()
    return pd.concat(samples, ignore_index=True)


def _save_figure(fig: plt.Figure, output_path: Path) -> Path:
    """Save one portable figure and close it to release plotting resources."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_rating_distribution(df: pd.DataFrame, output_path: Path) -> Path:
    """Save the number of reviews for each 1-to-5 star rating."""
    fig, ax = plt.subplots(figsize=(8, 5))
    rating_order = sorted(RATING_TO_SENTIMENT)
    palette = {
        rating: SENTIMENT_COLORS[RATING_TO_SENTIMENT[rating]]
        for rating in rating_order
    }
    sns.countplot(
        data=df,
        x=RATING_COLUMN,
        hue=RATING_COLUMN,
        order=rating_order,
        hue_order=rating_order,
        palette=palette,
        legend=False,
        ax=ax,
    )
    ax.set(title="Review Rating Distribution", xlabel="Rating (stars)", ylabel="Reviews")
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=2)
    return _save_figure(fig, output_path)


def plot_sentiment_distribution(df: pd.DataFrame, output_path: Path) -> Path:
    """Save class counts with percentages for the fixed sentiment class order."""
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df[LABEL_COLUMN].value_counts().reindex(SENTIMENT_LABELS, fill_value=0)
    sns.barplot(
        x=list(counts.index),
        y=list(counts.values),
        hue=list(counts.index),
        hue_order=SENTIMENT_LABELS,
        palette=SENTIMENT_COLORS,
        legend=False,
        ax=ax,
    )
    ax.set(title="Review Sentiment Distribution", xlabel="Sentiment", ylabel="Reviews")
    for index, count in enumerate(counts.values):
        percentage = count / len(df) * 100 if len(df) else 0
        ax.annotate(
            f"{count} ({percentage:.1f}%)",
            (index, count),
            ha="center",
            va="bottom",
            xytext=(0, 3),
            textcoords="offset points",
        )
    return _save_figure(fig, output_path)


def plot_word_count_by_sentiment(df: pd.DataFrame, output_path: Path) -> Path:
    """Save sentiment word-count boxplots with the y-axis clipped at p99."""
    plot_df = df[[LABEL_COLUMN]].copy()
    plot_df["word_count"] = _word_counts(df)
    upper_limit = float(plot_df["word_count"].quantile(0.99))
    if upper_limit <= 0:
        upper_limit = 1.0
    plot_df["sentiment_order"] = pd.Categorical(
        plot_df[LABEL_COLUMN], categories=SENTIMENT_LABELS, ordered=True
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        data=plot_df,
        x="sentiment_order",
        y="word_count",
        hue="sentiment_order",
        order=SENTIMENT_LABELS,
        hue_order=SENTIMENT_LABELS,
        palette=SENTIMENT_COLORS,
        dodge=False,
        legend=False,
        ax=ax,
    )
    ax.set_ylim(0, upper_limit)
    ax.set(
        title="Review Word Counts by Sentiment (y-axis clipped at 99th percentile)",
        xlabel="Sentiment",
        ylabel="Words per review (clipped at 99th percentile)",
    )
    return _save_figure(fig, output_path)


def plot_sentiment_by_department(df: pd.DataFrame, output_path: Path) -> Path:
    """Save a 100% stacked sentiment chart with department sample sizes."""
    counts = pd.crosstab(df[DEPARTMENT_COLUMN], df[LABEL_COLUMN]).reindex(
        columns=SENTIMENT_LABELS, fill_value=0
    )
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=True).index]
    percentages = counts.div(counts.sum(axis=1), axis=0).fillna(0)
    labels = [f"{department} (n={int(counts.loc[department].sum())})" for department in counts.index]

    fig, ax = plt.subplots(figsize=(10, max(5, len(counts) * 0.55)))
    left = np.zeros(len(percentages))
    for label in SENTIMENT_LABELS:
        widths = percentages[label].to_numpy()
        ax.barh(
            labels,
            widths,
            left=left,
            color=SENTIMENT_COLORS[label],
            label=label,
        )
        for row, width in enumerate(widths):
            if width >= 0.08:
                ax.text(
                    left[row] + width / 2,
                    row,
                    f"{width * 100:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                )
        left += widths
    ax.set(
        title="Sentiment Share by Department",
        xlabel="Share of department reviews",
        ylabel="Department (review count)",
        xlim=(0, 1),
    )
    ax.legend(title="Sentiment", loc="lower right")
    return _save_figure(fig, output_path)


def plot_negative_share_by_class(
    df: pd.DataFrame, output_path: Path, min_reviews: int = 100
) -> Path:
    """Save negative-label share by class for classes meeting the sample threshold."""
    counts = pd.crosstab(df[CLASS_COLUMN], df[LABEL_COLUMN]).reindex(
        columns=SENTIMENT_LABELS, fill_value=0
    )
    totals = counts.sum(axis=1)
    eligible = counts.loc[totals >= min_reviews]
    negative_share = eligible["negative"].div(totals.loc[eligible.index]).sort_values()
    labels = [
        f"{name} (n={int(totals.loc[name])})" for name in negative_share.index
    ]

    fig, ax = plt.subplots(figsize=(10, max(5, len(labels) * 0.35)))
    if len(negative_share):
        sns.barplot(
            x=negative_share.to_numpy() * 100,
            y=labels,
            color=SENTIMENT_COLORS["negative"],
            ax=ax,
        )
        for container in ax.containers:
            ax.bar_label(container, fmt="%.1f%%", padding=2)
    else:
        ax.text(0.5, 0.5, "No classes meet the minimum review count", ha="center")
    ax.set(
        title=f"Negative Sentiment Share by Class (minimum n={min_reviews})",
        xlabel="Negative reviews (%)",
        ylabel="Class (review count)",
    )
    return _save_figure(fig, output_path)


def plot_recommended_vs_sentiment(df: pd.DataFrame, output_path: Path) -> Path:
    """Save row-normalized sentiment percentages for recommendation values."""
    percentages = pd.crosstab(
        df[RECOMMENDED_COLUMN], df[LABEL_COLUMN], normalize="index"
    ).reindex(columns=SENTIMENT_LABELS, fill_value=0) * 100
    color_map = LinearSegmentedColormap.from_list(
        "sentiment_colors", [SENTIMENT_COLORS[label] for label in SENTIMENT_LABELS]
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        percentages,
        annot=True,
        fmt=".1f",
        cmap=color_map,
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Share within recommendation (%)"},
        ax=ax,
    )
    ax.set(
        title="Sentiment by Recommendation (row-normalized)",
        xlabel="Sentiment",
        ylabel="Recommended (0 = no, 1 = yes)",
    )
    return _save_figure(fig, output_path)
