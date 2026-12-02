"""
setup_nltk.py
=============
Downloads required NLTK corpora and tokenizer models if they are not
already present in the project's Python environment.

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
    ("tokenizers/punkt",            "punkt"),
    ("tokenizers/punkt_tab/english/", "punkt_tab"),
    ("corpora/stopwords",           "stopwords"),
    ("corpora/wordnet",             "wordnet"),
    ("corpora/omw-1.4",             "omw-1.4"),
]

# Resources whose absence means the script must exit with code 1.
# omw-1.4 is optional (nice-to-have) so it is not in this set.
REQUIRED = {"punkt", "punkt_tab", "stopwords", "wordnet"}
POS_TAGGER_RESOURCES = (
    "averaged_perceptron_tagger_eng",
    "averaged_perceptron_tagger",
)


def get_target_data_dir() -> Path | None:
    """Install into the active virtual environment when running inside one."""
    if sys.prefix != sys.base_prefix:
        return Path(sys.prefix) / "nltk_data"
    return None


def _search_paths(target_dir: Path | None) -> list[str] | None:
    """Restrict lookup to the venv nltk_data directory when running in a venv."""
    if target_dir is None:
        return None
    return [str(target_dir)]


def extract_resource_archive(
    resource_path: str,
    resource_id: str,
    target_dir: Path | None = None,
) -> None:
    """Extract a resource archive when only its ZIP file is present."""
    category = resource_path.split("/")[0]
    candidate_roots = (
        [target_dir]
        if target_dir is not None
        else [Path(entry) for entry in nltk.data.path]
    )
    for data_dir in candidate_roots:
        category_dir = data_dir / category
        archive_path = category_dir / f"{resource_id}.zip"
        extracted_path = category_dir / resource_id
        try:
            has_archive = archive_path.is_file()
            already_extracted = extracted_path.is_dir()
        except OSError:
            continue
        if has_archive and not already_extracted:
            with zipfile.ZipFile(archive_path) as archive:
                archive.extractall(category_dir)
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


def tokenizer_is_available() -> bool:
    """Verify word_tokenize works end-to-end using punkt_tab."""
    from nltk.tokenize import word_tokenize

    try:
        return word_tokenize("I don't like dresses.") == [
            "I", "do", "n't", "like", "dresses", "."
        ]
    except LookupError:
        return False


def resource_is_available(
    resource_path: str,
    resource_id: str,
    target_dir: Path | None = None,
) -> bool:
    """Check that the resource exists in target_dir and works when applicable."""
    search_paths = _search_paths(target_dir)
    try:
        nltk.data.find(resource_path, paths=search_paths)
    except LookupError:
        return False

    if resource_id == "wordnet":
        return wordnet_is_available()
    if resource_id == "punkt_tab":
        return tokenizer_is_available()
    if resource_id == "stopwords":
        from nltk.corpus import stopwords

        try:
            return "not" in stopwords.words("english")
        except LookupError:
            return False
    return True


def check_and_download(
    resource_path: str,
    resource_id: str,
    target_dir: Path | None = None,
) -> bool:
    """
    Check whether an NLTK resource is already present; download if missing.

    Returns True if the resource is available after the call, False otherwise.
    """
    extract_resource_archive(resource_path, resource_id, target_dir=target_dir)
    if resource_is_available(resource_path, resource_id, target_dir=target_dir):
        print(f"  [OK]       {resource_id:20s}  already present")
        return True

    # Resource not found - try downloading it.
    print(f"  [MISSING]  {resource_id:20s}  downloading...")
    download_kwargs: dict[str, object] = {"quiet": True}
    if target_dir is not None:
        target_dir.mkdir(parents=True, exist_ok=True)
        download_kwargs["download_dir"] = str(target_dir)

    try:
        if not nltk.download(resource_id, **download_kwargs):
            print(f"  [FAILED]   {resource_id:20s}  downloader reported failure")
            return False
        extract_resource_archive(resource_path, resource_id, target_dir=target_dir)
        if not resource_is_available(resource_path, resource_id, target_dir=target_dir):
            print(f"  [FAILED]   {resource_id:20s}  unavailable after download")
            return False
        print(f"  [DOWNLOADED] {resource_id:18s}  downloaded successfully")
        return True
    except Exception as exc:
        print(f"  [FAILED]   {resource_id:20s}  ERROR: {exc}")
        return False


def setup_pos_tagger(target_dir: Path | None = None) -> bool:
    """Install a compatible English POS tagger, preferring the current resource."""
    search_paths = _search_paths(target_dir)

    for resource_id in POS_TAGGER_RESOURCES:
        resource_path = f"taggers/{resource_id}/"
        extract_resource_archive(resource_path, resource_id, target_dir=target_dir)
        try:
            nltk.data.find(resource_path, paths=search_paths)
            nltk.pos_tag(["dresses", "run"])
            print(f"  [OK]       POS tagger           {resource_id} already present")
            return True
        except LookupError:
            continue

    download_kwargs: dict[str, object] = {"quiet": True}
    if target_dir is not None:
        target_dir.mkdir(parents=True, exist_ok=True)
        download_kwargs["download_dir"] = str(target_dir)

    for resource_id in POS_TAGGER_RESOURCES:
        print(f"  [MISSING]  POS tagger           downloading {resource_id}...")
        try:
            if not nltk.download(resource_id, **download_kwargs):
                print(f"  [FAILED]   POS tagger           {resource_id} download failed")
                continue
            extract_resource_archive(
                f"taggers/{resource_id}/", resource_id, target_dir=target_dir
            )
            nltk.data.find(f"taggers/{resource_id}/", paths=search_paths)
            nltk.pos_tag(["dresses", "run"])
            print(f"  [OK]       POS tagger           {resource_id} ready")
            return True
        except LookupError:
            print(f"  [FAILED]   POS tagger           {resource_id} unavailable after download")
        except Exception as exc:
            print(f"  [FAILED]   POS tagger           {resource_id} ERROR: {exc}")

    print("  [FAILED]   POS tagger           no supported tagger resource is available")
    return False


def main() -> int:
    target_dir = get_target_data_dir()
    if target_dir is not None:
        target_str = str(target_dir)
        if target_str not in nltk.data.path:
            nltk.data.path.insert(0, target_str)

    print("=" * 60)
    print("NLTK resource setup")
    if target_dir is not None:
        print(f"Target directory: {target_dir}")
    print("=" * 60)

    all_ok = True
    for resource_path, resource_id in RESOURCES:
        success = check_and_download(resource_path, resource_id, target_dir=target_dir)
        if not success and resource_id in REQUIRED:
            all_ok = False   # Only required resources cause a failure exit

    if not setup_pos_tagger(target_dir=target_dir):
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
