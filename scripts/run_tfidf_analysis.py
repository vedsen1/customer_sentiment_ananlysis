"""Fit train-only TF-IDF vectorizers and report sparse feature statistics."""

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import vstack
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

sys.stdout.reconfigure(encoding="ascii", errors="replace")

from feedback_sentiment.config import (
    LABEL_COLUMN,
    LIGHT_TEXT_COLUMN,
    NORMALIZED_TEXT_COLUMN,
    RANDOM_STATE,
    REVIEW_ID_COLUMN,
    TFIDF_COMPARISON_FIGURE_PATH,
    TFIDF_LIGHT_VECTORIZER_PATH,
    TFIDF_MAX_DF,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    TFIDF_NORMALIZED_VECTORIZER_PATH,
    TFIDF_REPORT_PATH,
    TFIDF_SUBLINEAR_TF,
    TEST_SIZE,
)
from feedback_sentiment.data_loader import (
    load_preprocessed_reviews,
    make_train_test_split,
)
from feedback_sentiment.tfidf_features import (
    fit_tfidf_features,
    matrix_statistics,
    save_tfidf_vectorizer,
    top_tfidf_terms,
    transform_tfidf_features,
)


TEXT_VIEWS = {
    "light": LIGHT_TEXT_COLUMN,
    "normalized": NORMALIZED_TEXT_COLUMN,
}


def _selected_review_examples(
    test_df: pd.DataFrame,
    test_matrix: sparse.spmatrix,
    vectorizer: TfidfVectorizer,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Describe selected held-out reviews by ID and their highest TF-IDF terms."""
    examples = []
    for row_index in range(min(limit, len(test_df))):
        review_id = test_df.iloc[row_index][REVIEW_ID_COLUMN]
        if hasattr(review_id, "item"):
            review_id = review_id.item()
        examples.append(
            {
                "review_id": review_id,
                "top_terms": top_tfidf_terms(
                    vectorizer, test_matrix, row_index, n_terms=10
                ),
            }
        )
    return examples


def _plot_representation_comparison(
    comparison: dict[str, dict[str, Any]], output_path: Path
) -> None:
    """Save a compact comparison of train-learned vocabulary and full sparsity."""
    names = list(comparison)
    vocabulary_sizes = [comparison[name]["vocabulary_size"] for name in names]
    sparsities = [comparison[name]["all_rows"]["sparsity"] for name in names]
    positions = np.arange(len(names))

    figure, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(positions, vocabulary_sizes, color="#4472c4")
    axes[0].set(
        title="Training vocabulary size",
        ylabel="Unique features",
        xticks=positions,
        xticklabels=names,
    )
    axes[1].bar(positions, sparsities, color="#70ad47")
    axes[1].set(
        title="All-row matrix sparsity",
        ylabel="Fraction of zero entries",
        ylim=(0, 1),
        xticks=positions,
        xticklabels=names,
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Run the controlled train/test TF-IDF comparison and save its artifacts."""
    dataset = load_preprocessed_reviews()
    required_columns = [LABEL_COLUMN, REVIEW_ID_COLUMN, *TEXT_VIEWS.values()]
    missing_columns = [column for column in required_columns if column not in dataset]
    if missing_columns:
        raise ValueError(
            "Preprocessed dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
    if dataset.empty:
        raise ValueError("Preprocessed dataset contains no reviews")
    if dataset[LABEL_COLUMN].isna().any():
        raise ValueError("Preprocessed dataset contains missing sentiment labels")
    if dataset[LABEL_COLUMN].nunique() < 2:
        raise ValueError("At least two sentiment classes are required for the split")

    train_df, test_df = make_train_test_split(dataset)
    report: dict[str, Any] = {
        "configuration": {
            "max_features": TFIDF_MAX_FEATURES,
            "min_df": TFIDF_MIN_DF,
            "max_df": TFIDF_MAX_DF,
            "ngram_range": list(TFIDF_NGRAM_RANGE),
            "sublinear_tf": TFIDF_SUBLINEAR_TF,
            "stop_words": None,
            "note": (
                "No stop-word list is applied so negations such as 'not' can "
                "remain useful features."
            ),
        },
        "split": {
            "train_documents": int(len(train_df)),
            "test_documents": int(len(test_df)),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified_by": LABEL_COLUMN,
            "fit_scope": "training partition only",
        },
        "representations": {},
        "comparison": {},
    }
    comparison: dict[str, dict[str, object]] = {}

    for view_name, text_column in TEXT_VIEWS.items():
        vectorizer, train_matrix = fit_tfidf_features(train_df[text_column])
        test_matrix = transform_tfidf_features(vectorizer, test_df[text_column])
        all_rows_matrix = vstack((train_matrix, test_matrix), format="csr")

        vectorizer_path = (
            TFIDF_LIGHT_VECTORIZER_PATH
            if view_name == "light"
            else TFIDF_NORMALIZED_VECTORIZER_PATH
        )
        save_tfidf_vectorizer(vectorizer, vectorizer_path)

        vocabulary = vectorizer.get_feature_names_out()
        view_report = {
            "vocabulary_size": int(len(vocabulary)),
            "example_vocabulary_terms": [str(term) for term in vocabulary[:25]],
            "train": matrix_statistics(train_matrix),
            "test": matrix_statistics(test_matrix),
            "all_rows": matrix_statistics(all_rows_matrix),
            "selected_test_reviews": _selected_review_examples(
                test_df, test_matrix, vectorizer
            ),
            "vectorizer_path": str(vectorizer_path),
        }
        report["representations"][view_name] = view_report
        comparison[view_name] = {
            "vocabulary_size": view_report["vocabulary_size"],
            "n_features": view_report["all_rows"]["n_features"],
            "all_rows": view_report["all_rows"],
        }

    report["comparison"] = comparison
    report["interpretation"] = (
        "Vocabulary size and sparsity describe representation, not classifier "
        "quality. Model performance must be evaluated separately in later phases."
    )

    TFIDF_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TFIDF_REPORT_PATH.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2, ensure_ascii=True)
        report_file.write("\n")

    _plot_representation_comparison(comparison, TFIDF_COMPARISON_FIGURE_PATH)

    print("TF-IDF configuration (fit on training partition only):")
    print(
        f"  max_features={TFIDF_MAX_FEATURES}, min_df={TFIDF_MIN_DF}, "
        f"max_df={TFIDF_MAX_DF}, ngram_range={TFIDF_NGRAM_RANGE}, "
        f"sublinear_tf={TFIDF_SUBLINEAR_TF}"
    )
    print(
        f"Documents: train={len(train_df)}, test={len(test_df)}, "
        f"all={len(dataset)}"
    )
    for view_name, view_report in report["representations"].items():
        stats = view_report["all_rows"]
        print(
            f"{view_name}: vocabulary={view_report['vocabulary_size']}, "
            f"shape={stats['matrix_shape']}, "
            f"nonzero={stats['nonzero_elements']}, "
            f"sparsity={stats['sparsity']:.6f}"
        )
        print(f"  Example terms: {view_report['example_vocabulary_terms'][:10]}")
        for example in view_report["selected_test_reviews"]:
            print(
                f"  Review {example['review_id']} top terms: "
                f"{example['top_terms']}"
            )
        print(f"  Saved train-fitted vectorizer: {view_report['vectorizer_path']}")
    print(f"Saved feature report: {TFIDF_REPORT_PATH}")
    print(f"Saved comparison figure: {TFIDF_COMPARISON_FIGURE_PATH}")
    print(
        "Vocabulary size and sparsity are representation statistics, "
        "not measures of model quality."
    )


if __name__ == "__main__":
    main()
