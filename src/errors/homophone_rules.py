"""Loader and lookup helpers for configurable Amharic homophone rules.

Owner: Tsion Birhanu (Student ID: Ugr /31331/15)
"""

from __future__ import annotations

import json
from pathlib import Path


def load_homophone_rules(file_path: str) -> dict:
    """Load configurable Amharic homophone and confusion rules from JSON.

    Args:
        file_path: Path to the JSON configuration file (e.g.,
            ``data/homophones/homophone_pairs.json``).

    Returns:
        Parsed dictionary containing ``homophone_groups``, ``pair_weights``,
        and configuration metadata.

    Raises:
        ValueError: If ``file_path`` is empty or the JSON structure is invalid.
        FileNotFoundError: If ``file_path`` does not exist.
    """
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("file_path must be a non-empty string.")

    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Homophone rules file not found: {file_path}")

    with path.open("r", encoding="utf-8") as file:
        rules = json.load(file)

    if not isinstance(rules, dict) or "homophone_groups" not in rules:
        raise ValueError("Invalid homophone rules JSON: missing 'homophone_groups'.")

    return rules


def build_homophone_lookup(rules: dict) -> dict[str, list[str]]:
    """Build a character-to-homophones mapping from loaded homophone rules.

    Args:
        rules: Dictionary returned by :func:`load_homophone_rules`.

    Returns:
        Dictionary mapping each Amharic character to a list of other
        homophone characters in the same phonetic order.
    """
    if not isinstance(rules, dict):
        raise TypeError("rules must be a dictionary.")

    lookup: dict[str, list[str]] = {}
    groups = rules.get("homophone_groups", {})
    for group_data in groups.values():
        for order_list in group_data.get("orders", []):
            for char in order_list:
                alternatives = [other for other in order_list if other != char]
                existing = lookup.setdefault(char, [])
                for alt in alternatives:
                    if alt not in existing:
                        existing.append(alt)

    # TODO: Support directional confusion likelihoods and dialect/keyboard-specific
    # confusion rules as research findings are added.
    return lookup


def get_homophone_variants(char: str, rules: dict) -> list[str]:
    """Return known homophone alternatives for a single Amharic character.

    Args:
        char: Single Ethiopic character.
        rules: Loaded homophone rules dictionary.

    Returns:
        List of alternative homophone characters (empty if none configured).
    """
    if not isinstance(char, str) or len(char) != 1:
        raise ValueError("char must be a single-character string.")

    lookup = build_homophone_lookup(rules)
    return lookup.get(char, [])
