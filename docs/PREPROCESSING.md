# Review Text Preprocessing

Phase 3 saves two text views per review. The original `Review Text` and every
row are retained. The companion lexicon baselines and their results are
documented in [NLP_METHODS.md](NLP_METHODS.md).

| View/step | Transformation | Reason |
|---|---|---|
| `text_light` | HTML entities are decoded; HTML tags and URLs are removed; curly quotes are normalized; whitespace is collapsed. Case, punctuation, exclamation marks, and emoji are kept. | TextBlob and VADER can use case, punctuation, and emoji as sentiment cues. |
| Normalized: contraction expansion | Lowercase text; expand common contractions and apostrophe-less negation typos. | Makes negations explicit and standardizes common review wording. |
| Normalized: tokenization | Replace non-letter characters with spaces and tokenize alphabetic words. | Creates predictable word tokens for later feature extraction. |
| Normalized: stopwords | Remove NLTK English stopwords except `no`, `nor`, `not`, `never`, `none`, `nothing`, `but`, `too`, `very`, `against`, and `only`. | Negations must remain because they reverse meaning; contrast and intensity terms also carry sentiment information. |
| Normalized: POS tagging and lemmatization | Tag the full token list before filtering; lemmatize remaining tokens using Penn-tag-derived WordNet parts of speech. | The tagger needs sentence context, and POS-aware lemmas better normalize verbs, adjectives, and adverbs. |
| `text_normalized` | Join lemmas with single spaces. Empty results are retained. | Provides a consistent text representation for TF-IDF and later ML phases without dropping rows here. |

## Measured Results

Generated from the 22,634 cleaned reviews by `scripts/preprocess_data.py`.

| Measure | Result |
|---|---:|
| Rows processed | 22,634 |
| Runtime for preprocessing and save (seconds) | 63.062 |
| Mean original words per review | 60.199 |
| Mean normalized tokens per review | 30.414 |
| Original lowercase whitespace-word vocabulary | 37,720 |
| Normalized vocabulary | 11,167 |
| Empty normalized reviews | 0 (0.000%) |
| Reviews containing `no`, `nor`, or `not` after contraction expansion | 12,264 |
| Such reviews that would lose a negation with default NLTK stopwords | 12,264 |

The default NLTK English stopword list includes `no`, `nor`, and `not`. The
preprocessor explicitly excludes them from the removal set, so negations remain
in normalized text.

## Most Common Normalized Tokens

| Token | Count | Token | Count |
|---|---:|---|---:|
| `not` | 18,298 | `but` | 16,549 |
| `dress` | 12,122 | `fit` | 10,886 |
| `size` | 10,393 | `love` | 10,314 |
| `wear` | 9,833 | `look` | 9,317 |
| `top` | 8,353 | `very` | 8,214 |
| `like` | 7,744 | `color` | 7,143 |
| `great` | 6,125 | `too` | 6,057 |
| `would` | 5,435 | `small` | 5,434 |
| `order` | 4,974 | `get` | 4,945 |
| `fabric` | 4,885 | `make` | 4,277 |

These are descriptive preprocessing results only; they are not sentiment scores
or model results.
