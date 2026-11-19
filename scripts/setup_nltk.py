"""
setup_nltk.py
=============
Downloads required NLTK corpora and tokenizer models if they are not
already present on the machine.

Usage:
    .venv\\Scripts\\python.exe scripts\\setup_nltk.py

Safe to run multiple times - it checks before downloading.
Exits with code 0 if all required resources are available.
Exits with code 1 if any required resource could not be obtained.
"""

import sys
import zipfile
from pathlib import Path

import nltk

# Keep setup messages safe for Windows consoles using legacy encodings.
sys.stdout.reconfigure(encoding="ascii", errors="replace")

# -- Resources to download -----------------------------------------------------
# punkt / punkt_tab  : sentence and word tokenisers
# stopwords          : common English stop words list
# wordnet            : lexical database used by lemmatisers
# omw-1.4            : Open Multilingual Wordnet (optional multilingual resource)
RESOURCES = [
    ("tokenizers/punkt",        "punkt"),
    ("tokenizers/punkt_tab",    "punkt_tab"),
    ("corpora/stopwords",       "stopwords"),
    ("corpora/wordnet",         "wordnet"),
    ("corpora/omw-1.4",         "omw-1.4"),
]

# Resources whose absence means the script must exit with code 1.
# omw-1.4 is optional (nice-to-have) so it is not in this set.
REQUIRED = {"punkt", "punkt_tab", "stopwords", "wordnet"}
POS_TAGGER_RESOURCES = (
    "averaged_perceptron_tagger_eng",
    "averaged_perceptron_tagger",
)


def extract_corpus_archive(resource_id: str) -> None:
    """Extract a corpus archive when only its ZIP file is present."""
    for data_dir in nltk.data.path:
        corpora_dir = Path(data_dir) / "corpora"
        archive_path = corpora_dir / f"{resource_id}.zip"
        extracted_path = corpora_dir / resource_id
        if archive_path.is_file() and not extracted_path.is_dir():
            with zipfile.ZipFile(archive_path) as archive:
                archive.extractall(corpora_dir)
            print(f"  [EXTRACTED] {resource_id:18s}  extracted existing archive")
            return


def wordnet_is_available() -> bool:
    """Check that WordNet can perform the project's expected lemmatizations."""
    from nltk.stem import WordNetLemmatizer

    try:
        lemmatizer = WordNetLemmatizer()
        return (
            lemmatizer.lemmatize("dresses") == "dress"
            and lemmatizer.lemmatize("running", pos="v") == "run"
        )
    except LookupError:
        return False


def resource_is_available(resource_path: str, resource_id: str) -> bool:
    if resource_id == "wordnet":
        return wordnet_is_available()
    try:
        nltk.data.find(resource_path)
        return True
    except LookupError:
        return False


def check_and_download(resource_path: str, resource_id: str) -> bool:
    """
    Check whether an NLTK resource is already present; download if missing.

    Returns True if the resource is available after the call, False otherwise.
    """
    extract_corpus_archive(resource_id)
    if resource_is_available(resource_path, resource_id):
        print(f"  [OK]       {resource_id:20s}  already present")
        return True

    # Resource not found - try downloading it.
    try:
        if not nltk.download(resource_id, quiet=True):
            print(f"  [FAILED]   {resource_id:20s}  downloader reported failure")
            return False
        extract_corpus_archive(resource_id)
        if not resource_is_available(resource_path, resource_id):
            print(f"  [FAILED]   {resource_id:20s}  unavailable after download")
            return False
        print(f"  [DOWNLOADED] {resource_id:18s}  downloaded successfully")
        return True
    except Exception as exc:
        print(f"  [FAILED]   {resource_id:20s}  ERROR: {exc}")
        return False


def setup_pos_tagger() -> bool:
    """Install a compatible English POS tagger, preferring the current resource."""
    import nltk

    for resource_id in POS_TAGGER_RESOURCES:
        try:
            nltk.data.find(f"taggers/{resource_id}/")
            nltk.pos_tag(["dresses", "run"])
            print(f"  [OK]       POS tagger           {resource_id} already present")
            return True
        except LookupError:
            continue

    for resource_id in POS_TAGGER_RESOURCES:
        print(f"  [INFO]     trying POS tagger     {resource_id}")
        try:
            if not nltk.download(resource_id, quiet=True):
                print(f"  [FAILED]   POS tagger           {resource_id} download failed")
                continue
            nltk.pos_tag(["dresses", "run"])
            print(f"  [OK]       POS tagger           {resource_id} ready")
            return True
        except LookupError:
            print(f"  [FAILED]   POS tagger           {resource_id} unavailable after download")

    print("  [FAILED]   POS tagger           no supported tagger resource is available")
    return False


def main() -> int:
    print("=" * 60)
    print("NLTK resource setup")
    print("=" * 60)

    all_ok = True
    for resource_path, resource_id in RESOURCES:
        success = check_and_download(resource_path, resource_id)
        if not success and resource_id in REQUIRED:
            all_ok = False   # Only required resources cause a failure exit

    if not setup_pos_tagger():
        all_ok = False

    print("=" * 60)
    if all_ok:
        print("All NLTK resources are ready.")
        return 0
    else:
        print("One or more REQUIRED NLTK resources could not be obtained.")
        print("Check your internet connection and re-run this script.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
