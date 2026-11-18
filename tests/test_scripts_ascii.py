"""Ensure scripts remain compatible with Windows legacy console encodings."""

from pathlib import Path


def test_every_project_script_contains_only_ascii_characters():
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"

    for script_path in scripts_dir.rglob("*.py"):
        script_path.read_text(encoding="utf-8").encode("ascii")
