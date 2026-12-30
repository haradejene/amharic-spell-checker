
"""
Amharic Spell Checker
Data Loader Module

Loads raw Amharic corpus files using UTF-8 encoding.
Uses streaming to support large datasets without loading
the entire corpus into memory.
"""

from collections.abc import Iterator
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

SUPPORTED_EXTENSIONS = {".txt"}


def load_text(file_path: str) -> str:
    """Load UTF-8 encoded Amharic text from a file path."""
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("file_path must be a non-empty string.")

    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Text file not found: {file_path}")

    return path.read_text(encoding="utf-8")


def iter_text_lines(
    file_path: str | Path,
    encoding: str = "utf-8"
) -> Iterator[str]:
    """
    Read a text file one line at a time.

    Args:
        file_path: Path to the text file.
        encoding: File encoding (UTF-8 by default).

    Yields:
        Individual non-empty text lines.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file, received: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    with path.open("r", encoding=encoding, errors="strict") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if line:
                yield line


def discover_text_files(
    directory: str | Path = RAW_DATA_DIR
) -> list[Path]:
    """
    Discover supported text files recursively.

    Args:
        directory: Directory containing raw datasets.

    Returns:
        Sorted list of supported text files.
    """
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Raw data directory does not exist: {directory}"
        )

    files = [
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    return sorted(files)


def get_corpus_file(
    split: str = "train",
    directory: str | Path = RAW_DATA_DIR
) -> Path:
    """
    Locate a specific corpus split.

    Args:
        split: train, test, or valid.
        directory: Root raw data directory.

    Returns:
        Path to the requested corpus file.
    """
    allowed_splits = {"train", "test", "valid"}

    if split not in allowed_splits:
        raise ValueError(
            f"Invalid split '{split}'. "
            f"Choose from {sorted(allowed_splits)}."
        )

    matches = list(Path(directory).rglob(f"{split}.txt"))

    if not matches:
        raise FileNotFoundError(
            f"Could not find {split}.txt inside {directory}"
        )

    if len(matches) > 1:
        raise ValueError(
            f"Multiple {split}.txt files found. "
            "Please specify the dataset structure."
        )

    return matches[0]


def load_corpus(
    split: str = "train",
    directory: str | Path = RAW_DATA_DIR,
    limit: int | None = None,
) -> Iterator[str]:
    """
    Load corpus text using a memory-efficient iterator.

    Args:
        split: Dataset split to load.
        directory: Raw dataset directory.
        limit: Optional maximum number of lines.

    Yields:
        Non-empty text lines.
    """
    if limit is not None and limit < 0:
        raise ValueError("Limit cannot be negative.")

    if limit == 0:
        return

    file_path = get_corpus_file(split, directory)

    for line_number, line in enumerate(
        iter_text_lines(file_path), start=1
    ):
        if limit is not None and line_number > limit:
            break

        yield line


if __name__ == "__main__":
    print("Amharic Corpus Data Loader")
    print("-" * 40)

    files = discover_text_files()

    print(f"Found {len(files)} text files.")

    for file_path in files:
        print(f"{file_path.name}: {file_path.stat().st_size:,} bytes")

    print("\nFirst 3 training lines:")

    for index, text in enumerate(load_corpus("train", limit=3), start=1):
        print(f"{index}. {text}")
