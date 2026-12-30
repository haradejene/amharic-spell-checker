"""Data processing package for the Amharic Spell Checker."""

from src.data.data_cleaner import clean_text
from src.data.data_loader import (
    discover_text_files,
    get_corpus_file,
    iter_text_lines,
    load_corpus,
    load_text,
)
from src.data.frequency_dictionary import (
    build_frequency_dictionary,
    generate_frequency_dictionary,
    load_frequency_dictionary,
    save_frequency_dictionary,
)
from src.data.tokenizer import tokenize

__all__ = [
    "build_frequency_dictionary",
    "clean_text",
    "discover_text_files",
    "generate_frequency_dictionary",
    "get_corpus_file",
    "iter_text_lines",
    "load_corpus",
    "load_frequency_dictionary",
    "load_text",
    "save_frequency_dictionary",
    "tokenize",
]
