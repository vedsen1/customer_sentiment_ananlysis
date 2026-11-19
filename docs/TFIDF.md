# TF-IDF Feature Engineering

Phase 4 turns each review into a numerical row that a later machine-learning
classifier can use. It compares the existing `text_light` and
`text_normalized` views without changing either preprocessing pipeline.

## Why Text Needs Numerical Features

A classifier works with numbers, not sentences. TF-IDF represents a review as
a vector: each position corresponds to a vocabulary term, and the value tells
how important that term is in the review relative to the collection.

For example, the review “The dress is lovely, but not comfortable” can be
represented by weights for terms such as `dress`, `lovely`, `not`, and
`comfortable`. Keeping `not` matters because it changes the meaning of
“comfortable.”

## Term Frequency and Inverse Document Frequency

**Term Frequency (TF)** measures how often a term appears in one document. This
project uses scikit-learn's sublinear term frequency: a term's raw count is
replaced with `1 + log(count)`. Repeating “comfortable” many times therefore
increases its weight less than linearly.

**Inverse Document Frequency (IDF)** reduces the weight of terms that occur in
many reviews. A common smoothed form is:

```text
IDF(term) = log((1 + number_of_documents) / (1 + documents_containing_term)) + 1
```

The unnormalized TF-IDF weight is `TF(term, review) * IDF(term)`. The default
scikit-learn L2 normalization then scales each nonzero review vector to unit
length. The IDF vocabulary and weights are learned when the vectorizer is
fitted.

## Unigrams, Bigrams, and Vocabulary

A **unigram** is one token, such as `fabric` or `comfortable`. A **bigram** is
two adjacent tokens, such as `not comfortable` or `soft fabric`. Bigrams can
preserve short phrases that a single-word representation would separate. They
also create more candidate features, so the vocabulary is capped.

The **vocabulary size** is the number of terms retained by the fitted
vectorizer. Each retained term is one matrix column. Terms that occur in too
few documents, appear in more than 95% of training documents, or fall outside
the feature cap are excluded by the configuration.

## Sparse Matrices

Most reviews contain only a small fraction of all possible vocabulary terms.
Their TF-IDF vectors therefore contain many zeros. A **sparse matrix** stores
the nonzero values and their positions instead of allocating space for every
zero. The analysis calculates matrix shape, nonzero count, and sparsity from
the sparse matrices directly; it does not densify the complete dataset.

## Project Configuration

Both representations use the same initial settings:

| Parameter | Value | Reason |
|---|---:|---|
| `max_features` | 20,000 | Bounds memory and computation while allowing common unigrams and bigrams. |
| `min_df` | 2 | Excludes terms seen in only one training review. |
| `max_df` | 0.95 | Excludes terms present in more than 95% of training reviews. |
| `ngram_range` | `(1, 2)` | Includes unigrams and short two-token phrases. |
| `sublinear_tf` | `True` | Dampens the effect of repeatedly using the same term. |
| stop words | none | Keeps potentially useful negations, especially `not`. |

These are starting feature-engineering choices, not tuned model settings.
Vocabulary size or a denser matrix does not imply better sentiment
classification; later phases must compare models on held-out data.

## Training-Only Fitting and Leakage

The script uses the project's deterministic, stratified 80/20 split. Each
vectorizer learns its vocabulary and IDF weights from the training partition
only. The held-out test reviews are transformed with that already-fitted
vectorizer.

If test text were used during fitting, its words and document frequencies
would influence the representation before model evaluation. That would leak
information from the held-out set into the training process. Phase 5 should
continue using the saved training-fitted vectorizer or fit it again inside a
training-only pipeline; it should not fit a vectorizer on all rows before
evaluation.

## Results on This Dataset

The measurements below are populated by running
`scripts/run_tfidf_analysis.py` against the project's saved preprocessed
dataset. Vocabulary size and feature counts are learned on the training rows;
the all-row matrices combine train and test transformations without refitting.

Measured from the project's 22,634 preprocessed reviews with `random_state=42`:
18,107 training documents and 4,527 held-out test documents. Each vectorizer
was fitted on the training partition only. Both retained the 20,000-feature
limit.

| Input view | Vocabulary / features | Matrix shape (all rows) | Nonzero values | Sparsity |
|---|---:|---:|---:|---:|
| `text_light` | 20,000 | 22,634 x 20,000 | 1,780,975 | 99.6066% |
| `text_normalized` | 20,000 | 22,634 x 20,000 | 959,601 | 99.7880% |

Both vocabularies reached the configured 20,000-feature cap, so the resulting
feature counts are equal; this does not mean their terms are identical. The
light representation has more nonzero entries because it retains more
surface forms and tokens, while normalization combines some inflections and
removes stop words. This difference describes the matrices, not which input
will produce a better classifier. Phase 5 must compare model performance on
held-out data.

Train and test matrices were also recorded separately in the JSON report. For
example, the light training matrix has 18,107 rows and 1,428,921 nonzero
entries; the normalized training matrix has the same row count and 771,222
nonzero entries. All matrices remain sparse when these statistics are
calculated.

The report includes the first 25 vocabulary terms for each fitted vectorizer
and the ten highest-weight terms for three selected held-out reviews per
representation. These terms are examples from the fitted feature space, not
sentiment rankings.

## Reproduce the Analysis

From the project root in PowerShell:

```powershell
.venv\Scripts\python.exe scripts\run_tfidf_analysis.py
```

The run saves a JSON report in `reports/metrics/`, a comparison figure in
`reports/figures/`, and two joblib artifacts under `models/`. The `light`
vectorizer belongs with `text_light`; the `normalized` vectorizer belongs with
`text_normalized`. Both are fitted on training data only.
