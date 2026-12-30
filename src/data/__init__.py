"""
Data processing package for the Amharic Spell Checker.
"""

from src.data.data_loader import (
    discover_text_files,
    get_corpus_file,
    iter_text_lines,
    load_corpus,
)

__all__ = [
    "discover_text_files",
    "get_corpus_file",
    "iter_text_lines",
    "load_corpus",
]