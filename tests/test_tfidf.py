"""Tests for reusable TF-IDF feature engineering."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from feedback_sentiment.config import (
    TFIDF_LIGHT_VECTORIZER_PATH,
    TFIDF_MAX_DF,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    TFIDF_NORMALIZED_VECTORIZER_PATH,
    TFIDF_REPORT_PATH,
)
from feedback_sentiment.data_loader import make_train_test_split
from feedback_sentiment.tfidf_features import (
    create_tfidf_vectorizer,
    fit_tfidf_features,
    load_tfidf_vectorizer,
    matrix_statistics,
    save_tfidf_vectorizer,
    top_tfidf_terms,
    transform_tfidf_features,
)


def test_vectorizer_uses_documented_feature_configuration():
    vectorizer = create_tfidf_vectorizer()
    parameters = vectorizer.get_params()

    assert parameters["max_features"] == TFIDF_MAX_FEATURES
    assert parameters["min_df"] == TFIDF_MIN_DF
    assert parameters["max_df"] == TFIDF_MAX_DF
    assert parameters["ngram_range"] == TFIDF_NGRAM_RANGE
    assert parameters["sublinear_tf"] is True
    assert parameters["stop_words"] is None


def test_fit_transform_returns_sparse_matrix_with_expected_shape():
    vectorizer, matrix = fit_tfidf_features(
        ["great dress great fit", "great fit", "poor dress"]
    )

    assert sparse.issparse(matrix)
    assert matrix.shape == (3, len(vectorizer.vocabulary_))
    assert matrix.nnz > 0
    assert vectorizer.vocabulary_["great"] >= 0


def test_matrix_statistics_and_top_terms_do_not_require_dense_matrix():
    vectorizer, matrix = fit_tfidf_features(
        ["great dress great fit", "great fit", "poor dress"]
    )

    statistics = matrix_statistics(matrix)
    terms = top_tfidf_terms(vectorizer, matrix, 0, n_terms=2)

    assert statistics["matrix_shape"] == list(matrix.shape)
    assert statistics["nonzero_elements"] == matrix.nnz
    assert statistics["sparsity"] == pytest.approx(
        1 - matrix.nnz / (matrix.shape[0] * matrix.shape[1])
    )
    assert len(terms) == 2
    assert terms[0]["score"] >= terms[1]["score"]


def test_empty_and_missing_documents_remain_aligned():
    vectorizer, matrix = fit_tfidf_features(
        ["comfortable dress", "comfortable fit", None, np.nan, pd.NA]
    )

    assert matrix.shape[0] == 5
    assert matrix.getrow(2).nnz == 0
    assert matrix.getrow(3).nnz == 0
    assert matrix.getrow(4).nnz == 0
    assert vectorizer.transform([""]).nnz == 0


def test_fit_rejects_empty_or_all_blank_corpora_with_clear_errors():
    with pytest.raises(ValueError, match="no documents"):
        fit_tfidf_features([])
    with pytest.raises(ValueError, match="no terms remain"):
        fit_tfidf_features(["", None])


def test_transform_handles_unseen_reviews_without_refitting():
    vectorizer, _ = fit_tfidf_features(
        ["great dress", "great fit", "nice dress"],
        create_tfidf_vectorizer(min_df=1, max_df=1.0, ngram_range=(1, 1)),
    )
    vocabulary_before = dict(vectorizer.vocabulary_)

    transformed = transform_tfidf_features(
        vectorizer, ["great unknownword", "onlynewtoken"]
    )

    assert transformed.shape == (2, len(vocabulary_before))
    assert transformed.getrow(0).nnz == 1
    assert transformed.getrow(1).nnz == 0
    assert vectorizer.vocabulary_ == vocabulary_before


def test_vectorizer_serialization_preserves_vocabulary_and_transform(tmp_path):
    vectorizer, original_matrix = fit_tfidf_features(
        ["great dress", "great fit", "nice dress"],
        create_tfidf_vectorizer(min_df=1, max_df=1.0, ngram_range=(1, 1)),
    )
    artifact_path = save_tfidf_vectorizer(vectorizer, tmp_path / "vectorizer.joblib")
    loaded = load_tfidf_vectorizer(artifact_path)

    assert loaded.vocabulary_ == vectorizer.vocabulary_
    np.testing.assert_allclose(
        loaded.transform(["great dress"]).toarray(),
        vectorizer.transform(["great dress"]).toarray(),
    )
    assert original_matrix.shape[1] == len(loaded.vocabulary_)


def test_train_only_fit_keeps_test_only_terms_out_of_vocabulary():
    training_reviews = [
        "soft dress fits well",
        "soft dress fits nicely",
        "comfortable fabric feels soft",
    ]
    held_out_reviews = ["quasar fabric is soft"]
    vectorizer, train_matrix = fit_tfidf_features(
        training_reviews,
        create_tfidf_vectorizer(min_df=1, max_df=1.0, ngram_range=(1, 1)),
    )
    test_matrix = transform_tfidf_features(vectorizer, held_out_reviews)

    assert train_matrix.shape[0] == len(training_reviews)
    assert "quasar" not in vectorizer.vocabulary_
    assert test_matrix.shape[1] == train_matrix.shape[1]
    assert test_matrix.nnz > 0


def test_train_test_split_is_used_with_project_split_contract():
    frame = pd.DataFrame(
        {
            "sentiment": ["negative"] * 10 + ["neutral"] * 10 + ["positive"] * 10,
            "text": [f"review {index}" for index in range(30)],
        }
    )

    train, test = make_train_test_split(frame)

    assert len(train) + len(test) == len(frame)
    assert set(train.index).isdisjoint(test.index)


def test_tfidf_artifact_paths_are_configured():
    assert TFIDF_LIGHT_VECTORIZER_PATH.name == "tfidf_light.joblib"
    assert TFIDF_NORMALIZED_VECTORIZER_PATH.name == "tfidf_normalized.joblib"
    assert TFIDF_REPORT_PATH.name == "tfidf_analysis.json"
