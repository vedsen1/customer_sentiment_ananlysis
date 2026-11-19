"""Reusable TF-IDF vectorizer helpers for review text."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import joblib
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from feedback_sentiment.config import (
    TFIDF_MAX_DF,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    TFIDF_SUBLINEAR_TF,
)


def create_tfidf_vectorizer(
    max_features: int | None = TFIDF_MAX_FEATURES,
    min_df: int | float = TFIDF_MIN_DF,
    max_df: int | float = TFIDF_MAX_DF,
    ngram_range: tuple[int, int] = TFIDF_NGRAM_RANGE,
    sublinear_tf: bool = TFIDF_SUBLINEAR_TF,
) -> TfidfVectorizer:
    """Create the configured vectorizer, allowing explicit experiment overrides."""
    # No stop-word list is applied so sentiment-bearing terms such as "not" remain.
    return TfidfVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        ngram_range=ngram_range,
        sublinear_tf=sublinear_tf,
    )


def _prepare_documents(texts: str | Iterable[Any]) -> list[str]:
    """Convert input values to documents, treating non-text values as empty."""
    if isinstance(texts, str):
        documents = [texts]
    else:
        try:
            documents = list(texts)
        except TypeError as error:
            raise TypeError(
                "texts must be a string or an iterable of text values"
            ) from error
    return [text if isinstance(text, str) else "" for text in documents]


def fit_tfidf_features(
    texts: str | Iterable[Any],
    vectorizer: TfidfVectorizer | None = None,
) -> tuple[TfidfVectorizer, sparse.csr_matrix]:
    """Fit on the supplied documents and return the vectorizer and sparse matrix."""
    fitted_vectorizer = vectorizer or create_tfidf_vectorizer()
    documents = _prepare_documents(texts)
    if not documents:
        raise ValueError("Cannot fit TF-IDF because no documents were provided")
    try:
        features = fitted_vectorizer.fit_transform(documents).tocsr()
    except ValueError as error:
        if "empty vocabulary" in str(error).lower():
            raise ValueError(
                "Cannot fit TF-IDF: no terms remain after tokenization and "
                "document-frequency filtering"
            ) from error
        raise
    return fitted_vectorizer, features


def transform_tfidf_features(
    vectorizer: TfidfVectorizer, texts: str | Iterable[Any]
) -> sparse.csr_matrix:
    """Transform documents with a fitted vectorizer without changing its vocabulary."""
    if not hasattr(vectorizer, "vocabulary_"):
        raise ValueError("The TF-IDF vectorizer must be fitted before transform")
    return vectorizer.transform(_prepare_documents(texts)).tocsr()


def matrix_statistics(matrix: sparse.spmatrix) -> dict[str, Any]:
    """Return shape and sparsity statistics without densifying the matrix."""
    if not sparse.issparse(matrix):
        raise TypeError("matrix must be a SciPy sparse matrix")
    rows, columns = matrix.shape
    total_values = rows * columns
    nonzero_elements = int(matrix.nnz)
    return {
        "n_documents": int(rows),
        "n_features": int(columns),
        "matrix_shape": [int(rows), int(columns)],
        "nonzero_elements": nonzero_elements,
        "sparsity": (
            float(1 - nonzero_elements / total_values) if total_values else 0.0
        ),
    }


def top_tfidf_terms(
    vectorizer: TfidfVectorizer,
    matrix: sparse.spmatrix,
    row_index: int,
    n_terms: int = 10,
) -> list[dict[str, float | str]]:
    """Return the highest-weight terms for one sparse document row."""
    if not hasattr(vectorizer, "vocabulary_"):
        raise ValueError("The TF-IDF vectorizer must be fitted before terms are read")
    if row_index < 0 or row_index >= matrix.shape[0]:
        raise IndexError(f"row_index {row_index} is outside the matrix")
    if n_terms < 1:
        raise ValueError("n_terms must be at least one")

    feature_names = vectorizer.get_feature_names_out()
    row = matrix.getrow(row_index)
    ranked = sorted(
        zip(row.indices, row.data),
        key=lambda item: (-float(item[1]), str(feature_names[item[0]])),
    )[:n_terms]
    return [
        {"term": str(feature_names[index]), "score": float(score)}
        for index, score in ranked
    ]


def save_tfidf_vectorizer(vectorizer: TfidfVectorizer, path: Path) -> Path:
    """Serialize a fitted vectorizer to the requested path with joblib."""
    if not hasattr(vectorizer, "vocabulary_"):
        raise ValueError("Only a fitted TF-IDF vectorizer can be saved")
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, output_path)
    return output_path


def load_tfidf_vectorizer(path: Path) -> TfidfVectorizer:
    """Load a joblib vectorizer artifact and check its type and fitted state."""
    loaded = joblib.load(Path(path))
    if not isinstance(loaded, TfidfVectorizer):
        raise TypeError("Saved artifact is not a TfidfVectorizer")
    if not hasattr(loaded, "vocabulary_"):
        raise ValueError("Saved TF-IDF vectorizer has not been fitted")
    return loaded
