"""Create sentiment-preserving and normalized views of review text."""

import html
import re
from collections import OrderedDict
from functools import lru_cache
from typing import Any

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from feedback_sentiment.config import (
    LIGHT_TEXT_COLUMN,
    NORMALIZED_TEXT_COLUMN,
    TEXT_COLUMN,
)


# Keep negations and contrast/intensity words because they change sentiment meaning.
# Negations reverse polarity; contrast and intensity terms carry useful sentiment cues.
KEEP_WORDS = frozenset(
    {
        "no",
        "nor",
        "not",
        "never",
        "none",
        "nothing",
        "but",
        "too",
        "very",
        "against",
        "only",
    }
)

_TYPO_EXPANSIONS = {
    "dont": "do not",
    "doesnt": "does not",
    "didnt": "did not",
    "isnt": "is not",
    "wasnt": "was not",
    "arent": "are not",
    "werent": "were not",
    "cant": "can not",
    "wont": "will not",
    "couldnt": "could not",
    "wouldnt": "would not",
    "shouldnt": "should not",
    "havent": "have not",
    "hasnt": "has not",
    "hadnt": "had not",
}

_SPECIAL_CONTRACTIONS = {
    "won't": "will not",
    "can't": "can not",
    "cannot": "can not",
    "ain't": "is not",
}


def light_clean_text(text: Any) -> str:
    """Remove markup and links while preserving the original sentiment signals."""
    # Non-string values represent absent text here; converting them would create fake words.
    if not isinstance(text, str):
        return ""

    cleaned = html.unescape(text)
    cleaned = re.sub(r"<[^>]*>", " ", cleaned)
    cleaned = re.sub(r"(?i)\b(?:https?://|www\.)\S+", " ", cleaned)
    cleaned = cleaned.replace("\u2018", "'").replace("\u2019", "'")
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def expand_contractions(text: Any) -> str:
    """Expand common English contractions and apostrophe-less negation typos."""
    # Expansion keeps negation as an explicit token for later filtering and modeling.
    if not isinstance(text, str):
        return ""

    expanded = text
    for contraction, replacement in _SPECIAL_CONTRACTIONS.items():
        expanded = re.sub(
            rf"\b{re.escape(contraction)}\b", replacement, expanded
        )
    expanded = re.sub(r"\b([a-z]+)n't\b", r"\1 not", expanded)

    for typo, replacement in _TYPO_EXPANSIONS.items():
        expanded = re.sub(rf"\b{typo}\b", replacement, expanded)

    expanded = re.sub(r"\b([a-z]+)'(?:s|re|ve|ll|d|m)\b", r"\1", expanded)
    return expanded


@lru_cache(maxsize=1)
def get_stopwords() -> frozenset[str]:
    """Return NLTK English stopwords except sentiment-bearing KEEP_WORDS."""
    # Removing negations would reverse or erase the meaning of many reviews.
    return frozenset(stopwords.words("english")) - KEEP_WORDS


def tokenize_words(text: Any) -> list[str]:
    """Lowercase, expand contractions, and return alphabetic English tokens."""
    # Tokenizing after punctuation replacement prevents punctuation from joining words.
    if not isinstance(text, str):
        return []

    normalized = expand_contractions(text.lower())
    normalized = re.sub(r"[^a-z]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        return []
    return [
        token
        for token in word_tokenize(normalized)
        if token.isalpha()
    ]


def _wordnet_pos(penn_tag: str) -> str:
    """Map Penn Treebank tags to the four WordNet part-of-speech values."""
    # WordNet needs a coarse POS category to lemmatize verbs and adjectives correctly.
    if penn_tag.startswith("J"):
        return WordNetLemmatizer.ADJ
    if penn_tag.startswith("V"):
        return WordNetLemmatizer.VERB
    if penn_tag.startswith("R"):
        return WordNetLemmatizer.ADV
    return WordNetLemmatizer.NOUN


def _normalization_stages(
    tokens: list[str],
) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Tag all tokens, then filter and lemmatize while preserving stage results."""
    # POS tagging first preserves the full sentence context needed to identify word use.
    tagged_tokens = nltk.pos_tag(tokens)
    stopword_set = get_stopwords()
    filtered_tokens = [
        token for token, _ in tagged_tokens
        if token not in stopword_set and len(token) >= 2
    ]
    # Lemmatization follows filtering to avoid spending work on discarded stopwords.
    lemmatizer = WordNetLemmatizer()
    lemmas = []
    for token, tag in tagged_tokens:
        if token not in stopword_set and len(token) >= 2:
            lemmas.append(lemmatizer.lemmatize(token, pos=_wordnet_pos(tag)))
    return tagged_tokens, filtered_tokens, lemmas


def normalize_to_tokens(text: Any) -> list[str]:
    """Return lowercased, stopword-filtered, POS-aware lemmatized tokens."""
    # Keeping negations and tagging before filtering retain sentiment and grammar cues.
    tokens = tokenize_words(text)
    if not tokens:
        return []
    _, _, lemmas = _normalization_stages(tokens)
    return lemmas


def normalize_text(text: Any) -> str:
    """Join normalized tokens into the whitespace-separated model text."""
    # A single space makes the saved representation predictable for later vectorization.
    return " ".join(normalize_to_tokens(text))


def preprocess_dataframe(
    df: pd.DataFrame, text_column: str = TEXT_COLUMN
) -> pd.DataFrame:
    """Return a copy with light-cleaned and normalized text columns added."""
    # Separate output columns keep the original wording available for every row.
    if text_column not in df.columns:
        raise KeyError(f"Text column {text_column!r} is not present in the DataFrame")
    processed = df.copy()
    light_text = processed[text_column].map(light_clean_text)
    processed[LIGHT_TEXT_COLUMN] = light_text
    processed[NORMALIZED_TEXT_COLUMN] = light_text.map(normalize_text)
    return processed


def preprocessing_walkthrough(text: Any) -> dict[str, Any]:
    """Return ordered intermediate values to teach each normalization stage."""
    # Exposing every intermediate value makes the processing order easy to inspect.
    light_cleaned = light_clean_text(text)
    expanded = expand_contractions(light_cleaned.lower())
    tokens = tokenize_words(light_cleaned)
    tagged_tokens, filtered_tokens, lemmas = _normalization_stages(tokens) if tokens else (
        [],
        [],
        [],
    )
    final_text = " ".join(lemmas)
    return OrderedDict(
        [
            ("original", text),
            ("light_cleaned", light_cleaned),
            ("lowercased_and_expanded", expanded),
            ("tokens", tokens),
            ("pos_tags", tagged_tokens),
            ("after_stopword_removal", filtered_tokens),
            ("lemmas", lemmas),
            ("final_text", final_text),
        ]
    )
