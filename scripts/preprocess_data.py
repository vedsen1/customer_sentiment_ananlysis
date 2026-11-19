"""Build and report light-cleaned and normalized review text."""

import json
import sys
import time
from collections import Counter

import pandas as pd
from nltk.corpus import stopwords

sys.stdout.reconfigure(encoding="ascii", errors="replace")

from feedback_sentiment.config import (
    LABEL_COLUMN,
    LIGHT_TEXT_COLUMN,
    NORMALIZED_TEXT_COLUMN,
    PREPROCESSING_REPORT_PATH,
    PREPROCESSED_DATASET_PATH,
    RANDOM_STATE,
    TEXT_COLUMN,
)
from feedback_sentiment.data_loader import (
    load_clean_reviews,
    load_preprocessed_reviews,
    save_preprocessed_reviews,
)
from feedback_sentiment.preprocessing import (
    preprocess_dataframe,
    preprocessing_walkthrough,
    tokenize_words,
)


def _safe_preview(text: object, limit: int = 150) -> str:
    """Make review examples printable in legacy consoles and keep them brief."""
    # ASCII replacement keeps arbitrary customer text safe for Windows terminals.
    return str(text).encode("ascii", errors="replace").decode("ascii")[:limit]


def _select_examples(df: pd.DataFrame) -> pd.DataFrame:
    """Select eight reproducible examples with at least two of each polarity."""
    # Required examples are sampled by label first so random selection cannot omit a class.
    selected_parts = []
    for label in ("negative", "positive"):
        group = df.loc[df[LABEL_COLUMN].eq(label)]
        if len(group) < 2:
            raise ValueError(f"At least two {label} reviews are required for examples")
        selected_parts.append(group.sample(n=2, random_state=RANDOM_STATE))

    selected_indices = set(pd.concat(selected_parts).index)
    remaining = df.loc[~df.index.isin(selected_indices)]
    selected_parts.append(
        remaining.sample(n=8 - len(selected_indices), random_state=RANDOM_STATE)
    )
    return pd.concat(selected_parts).sample(frac=1, random_state=RANDOM_STATE)


def main() -> None:
    """Preprocess all cleaned reviews and save a report and teaching examples."""
    clean_df = load_clean_reviews()
    start_time = time.perf_counter()
    preprocessed_df = preprocess_dataframe(clean_df)
    save_preprocessed_reviews(preprocessed_df, PREPROCESSED_DATASET_PATH)
    runtime_seconds = time.perf_counter() - start_time

    original_words = [
        word.lower()
        for text in clean_df[TEXT_COLUMN]
        if isinstance(text, str)
        for word in text.split()
    ]
    original_word_counts = clean_df[TEXT_COLUMN].map(
        lambda text: len(text.split()) if isinstance(text, str) else 0
    )
    normalized_tokens = [
        token
        for text in preprocessed_df[NORMALIZED_TEXT_COLUMN]
        for token in str(text).split()
    ]
    normalized_word_counts = preprocessed_df[NORMALIZED_TEXT_COLUMN].map(
        lambda text: len(str(text).split())
    )
    empty_normalized_count = int(
        preprocessed_df[NORMALIZED_TEXT_COLUMN].eq("").sum()
    )
    rows = len(preprocessed_df)
    negation_words = {"no", "nor", "not"}
    reviews_containing_negation = int(
        clean_df[TEXT_COLUMN]
        .map(lambda text: bool(negation_words.intersection(tokenize_words(text))))
        .sum()
    )

    # NLTK's default English stopword list contains no, nor, and not; these same reviews
    # would lose an explicit negation if KEEP_WORDS were not removed from that list.
    default_stopwords = set(stopwords.words("english"))
    assert negation_words.issubset(default_stopwords)
    report = {
        "rows": int(rows),
        "runtime_seconds": float(runtime_seconds),
        "mean_words_original": (
            float(original_word_counts.mean()) if rows else 0.0
        ),
        "mean_tokens_normalized": (
            float(normalized_word_counts.mean()) if rows else 0.0
        ),
        "vocabulary_size_original": int(len(set(original_words))),
        "vocabulary_size_normalized": int(len(set(normalized_tokens))),
        "empty_normalized_count": empty_normalized_count,
        "empty_normalized_percentage": (
            empty_normalized_count / rows * 100 if rows else 0.0
        ),
        "reviews_containing_negation_words": reviews_containing_negation,
        "reviews_that_would_lose_negation_with_default_stopwords": (
            reviews_containing_negation
        ),
        "top_20_normalized_tokens": [
            {"token": token, "count": count}
            for token, count in Counter(normalized_tokens).most_common(20)
        ],
    }

    PREPROCESSING_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PREPROCESSING_REPORT_PATH.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2, ensure_ascii=True)
        report_file.write("\n")

    print(f"Rows: {report['rows']}")
    print(f"Runtime seconds: {report['runtime_seconds']:.3f}")
    print(f"Mean original words: {report['mean_words_original']:.3f}")
    print(f"Mean normalized tokens: {report['mean_tokens_normalized']:.3f}")
    print(f"Original vocabulary size: {report['vocabulary_size_original']}")
    print(f"Normalized vocabulary size: {report['vocabulary_size_normalized']}")
    print(
        "Empty normalized reviews: "
        f"{report['empty_normalized_count']} "
        f"({report['empty_normalized_percentage']:.3f}%)"
    )
    print(
        "Reviews containing no/nor/not: "
        f"{report['reviews_containing_negation_words']}"
    )
    print(
        "Reviews that would lose negation with default stopwords: "
        f"{report['reviews_that_would_lose_negation_with_default_stopwords']}"
    )
    print(f"Top normalized tokens: {report['top_20_normalized_tokens']}")
    print(f"Saved preprocessed reviews: {PREPROCESSED_DATASET_PATH}")
    print(f"Saved preprocessing report: {PREPROCESSING_REPORT_PATH}")

    sentence = (
        "I don't LOVE this dress!!! It's too small, but the fabric isn't bad. "
        "http://example.com"
    )
    walkthrough = preprocessing_walkthrough(sentence)
    print("Preprocessing walkthrough:")
    for stage, value in walkthrough.items():
        print(f"  {stage}: {value}")

    examples = _select_examples(preprocessed_df)
    print("Before/after examples:")
    for _, row in examples.iterrows():
        print(f"  Sentiment: {row[LABEL_COLUMN]}")
        print(f"    original: {_safe_preview(row[TEXT_COLUMN])}")
        print(f"    text_light: {_safe_preview(row[LIGHT_TEXT_COLUMN])}")
        print(
            "    text_normalized: "
            f"{_safe_preview(row[NORMALIZED_TEXT_COLUMN])}"
        )

    # Confirm the saved CSV loader preserves intentionally empty normalized strings.
    load_preprocessed_reviews(PREPROCESSED_DATASET_PATH)


if __name__ == "__main__":
    main()
