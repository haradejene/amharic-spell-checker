"""Data loading utilities for raw and processed Amharic text corpora.

Owner: Hermela Kassahun (Student ID: Ugr /30673/15)
"""

from __future__ import annotations

from pathlib import Path


def load_text(file_path: str) -> str:
    """Load UTF-8 encoded Amharic text from a file path.

    Args:
        file_path: Path to the input text file.

    Returns:
        The file contents as a single string.

    Raises:
        ValueError: If ``file_path`` is empty or not a string.
        FileNotFoundError: If the target file does not exist.
    """
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("file_path must be a non-empty string.")

    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Text file not found: {file_path}")

    return path.read_text(encoding="utf-8")


def load_corpus_directory(directory_path: str, extension: str = ".txt") -> list[str]:
    """Load all text files with a given extension from a directory.

    Args:
        directory_path: Path to the folder containing corpus files.
        extension: File extension to include (default ``'.txt'``).

    Returns:
        A list of loaded text strings, one per file.

    Raises:
        ValueError: If ``directory_path`` is invalid.
        FileNotFoundError: If the directory does not exist.
    """
    if not isinstance(directory_path, str) or not directory_path.strip():
        raise ValueError("directory_path must be a non-empty string.")

    directory = Path(directory_path)
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory_path}")

    # TODO: Add support for reading CSV/JSONL corpora and tracking source metadata.
    texts: list[str] = []
    for file_path in sorted(directory.glob(f"*{extension}")):
        if file_path.is_file():
            texts.append(load_text(str(file_path)))
    return texts
