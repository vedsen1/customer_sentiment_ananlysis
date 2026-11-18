"""
check_environment.py
====================
Verifies that the development environment is correctly set up for the
Customer Feedback Sentiment Analysis project.

Usage:
    .venv\\Scripts\\python.exe scripts\\check_environment.py

Exit codes:
    0  -  PASS: everything is in order
    1  -  FAIL: one or more checks failed (see output for details)
"""

import sys
import platform
import importlib.metadata

# Keep output safe for Windows consoles using legacy encodings.
sys.stdout.reconfigure(encoding="ascii", errors="replace")

# -- Helper --------------------------------------------------------------------

def section(title: str) -> None:
    """Print a clearly visible section header."""
    print()
    print("-" * 60)
    print(f"  {title}")
    print("-" * 60)


# -- Tracking failures ---------------------------------------------------------
failures: list[str] = []


# ==============================================================================
# 1. Python version and platform
# ==============================================================================
section("1. Python runtime")

print(f"  Python version : {sys.version}")
print(f"  Platform       : {platform.platform()}")

in_venv = sys.prefix != sys.base_prefix
venv_status = "YES (running inside a virtual environment)" if in_venv else "NO - WARNING: not running inside a virtual environment!"
print(f"  Virtual env    : {venv_status}")
if not in_venv:
    print("  -> Run via: .venv\\Scripts\\python.exe scripts\\check_environment.py")


# ==============================================================================
# 2. Package imports and versions
# ==============================================================================
section("2. Package availability")

# Each entry: (import_name, distribution_name_on_PyPI)
# Note: scikit-learn is imported as "sklearn" but its dist name is "scikit-learn".
PACKAGES = [
    ("numpy",           "numpy"),
    ("pandas",          "pandas"),
    ("nltk",            "nltk"),
    ("textblob",        "textblob"),
    ("vaderSentiment",  "vaderSentiment"),
    ("sklearn",         "scikit-learn"),
    ("matplotlib",      "matplotlib"),
    ("seaborn",         "seaborn"),
    ("plotly",          "plotly"),
    ("wordcloud",       "wordcloud"),
    ("streamlit",       "streamlit"),
    ("joblib",          "joblib"),
    ("pytest",          "pytest"),
]

for import_name, dist_name in PACKAGES:
    try:
        __import__(import_name)
        version = importlib.metadata.version(dist_name)
        print(f"  [OK]  {dist_name:20s}  {version}")
    except ImportError as exc:
        print(f"  [FAIL] {dist_name:19s}  ImportError: {exc}")
        failures.append(f"Import failed: {dist_name}")
    except importlib.metadata.PackageNotFoundError:
        print(f"  [WARN] {dist_name:19s}  imported but version not found in metadata")


# ==============================================================================
# 3. NLTK resource availability
# ==============================================================================
section("3. NLTK resources")

import nltk  # noqa: E402  (imported after the import-check block intentionally)

NLTK_RESOURCES = [
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords",    "stopwords"),
]

nltk_missing = []
for resource_path, resource_name in NLTK_RESOURCES:
    try:
        nltk.data.find(resource_path)
        print(f"  [OK]  {resource_name}")
    except LookupError:
        print(f"  [MISSING] {resource_name}")
        nltk_missing.append(resource_name)

if nltk_missing:
    print()
    print("  -> Run the following command to download missing resources:")
    print("    .venv\\Scripts\\python.exe scripts\\setup_nltk.py")
    failures.append(f"Missing NLTK resources: {', '.join(nltk_missing)}")


# ==============================================================================
# 4. Smoke tests
# ==============================================================================
section("4. Smoke tests")

TEST_SENTENCE = "I love this dress, it fits perfectly!"

# -- VADER smoke test ----------------------------------------------------------
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    vader_analyzer = SentimentIntensityAnalyzer()
    vader_scores = vader_analyzer.polarity_scores(TEST_SENTENCE)
    compound = vader_scores["compound"]
    print(f"  VADER compound score for test sentence : {compound:+.4f}")
    print(f"    (sentence: \"{TEST_SENTENCE}\")")
except Exception as exc:
    print(f"  [FAIL] VADER smoke test: {exc}")
    failures.append(f"VADER smoke test failed: {exc}")

# -- TextBlob smoke test -------------------------------------------------------
try:
    from textblob import TextBlob
    blob = TextBlob(TEST_SENTENCE)
    polarity = blob.sentiment.polarity
    print(f"  TextBlob polarity for test sentence    : {polarity:+.4f}")
except Exception as exc:
    print(f"  [FAIL] TextBlob smoke test: {exc}")
    failures.append(f"TextBlob smoke test failed: {exc}")

# -- WordNet smoke test --------------------------------------------------------
from nltk.stem import WordNetLemmatizer

wordnet_lemmatizer = WordNetLemmatizer()
wordnet_failed = False
for label, word, pos, expected in (
    ("noun", "dresses", "n", "dress"),
    ("verb", "running", "v", "run"),
):
    try:
        lemma = wordnet_lemmatizer.lemmatize(word, pos=pos)
        print(f"  WordNet {label} lemma ({word})           : {lemma}")
        if lemma != expected:
            print(f"  [FAIL] Expected {expected!r}, got {lemma!r}")
            wordnet_failed = True
    except LookupError as exc:
        print(f"  WordNet {label} lemma ({word})           : [FAIL] {exc}")
        wordnet_failed = True

if wordnet_failed:
    failures.append("WordNet lemmatization smoke test failed")

# -- POS tagger smoke test -----------------------------------------------------
try:
    pos_tags = nltk.pos_tag(["dresses", "run"])
    print(f"  NLTK POS tags for test words             : {pos_tags}")
except LookupError as exc:
    print(f"  [FAIL] NLTK POS tagger smoke test: {exc}")
    failures.append("NLTK POS tagger smoke test failed")


# ==============================================================================
# 5. Project structure
# ==============================================================================
section("5. Project structure")

from pathlib import Path  # noqa: E402

try:
    from feedback_sentiment.config import (  # noqa: E402
        PROJECT_ROOT,
        DATA_RAW_DIR, DATA_PROCESSED_DIR, DATA_SAMPLE_DIR,
        MODELS_DIR, REPORTS_FIGURES_DIR, REPORTS_METRICS_DIR,
        RAW_DATASET_PATH,
    )

    print(f"  PROJECT_ROOT : {PROJECT_ROOT}")
    print()

    # Check each expected directory
    EXPECTED_DIRS = {
        "data/raw":          DATA_RAW_DIR,
        "data/processed":    DATA_PROCESSED_DIR,
        "data/sample":       DATA_SAMPLE_DIR,
        "models":            MODELS_DIR,
        "reports/figures":   REPORTS_FIGURES_DIR,
        "reports/metrics":   REPORTS_METRICS_DIR,
    }

    for label, path in EXPECTED_DIRS.items():
        status = "EXISTS" if path.is_dir() else "MISSING"
        print(f"  {status:7s}  {label}")

    print()

    # Dataset file (NOT FOUND is a warning, not a failure - added before Phase 2)
    if RAW_DATASET_PATH.exists():
        print(f"  Dataset file : FOUND  - {RAW_DATASET_PATH.name}")
    else:
        print(f"  Dataset file : NOT FOUND (expected at data/raw/{RAW_DATASET_PATH.name})")
        print("  -> Download from Kaggle and place it there before Phase 2.")

except ImportError as exc:
    print(f"  [FAIL] Could not import config: {exc}")
    failures.append(f"Config import failed: {exc}")


# ==============================================================================
# 6. Summary
# ==============================================================================
section("6. Summary")

if failures:
    print("  [FAIL] - the following checks did not pass:")
    for f in failures:
        print(f"    - {f}")
    print()
    sys.exit(1)
else:
    print("  [PASS] - all checks passed. Environment is ready.")
    print()
    sys.exit(0)
