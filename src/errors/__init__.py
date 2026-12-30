"""Homophone rules and synthetic spelling error generation package.

Exports are loaded lazily so the modules can also be run as scripts
(``python -m src.errors.error_generator``) without a double-import warning.
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    "SUPPORTED_ERROR_TYPES": "src.errors.error_generator",
    "find_split_overlap": "src.errors.error_generator",
    "generate_error_dataset": "src.errors.error_generator",
    "generate_split_datasets": "src.errors.error_generator",
    "generate_synthetic_error": "src.errors.error_generator",
    "generate_synthetic_error_with_type": "src.errors.error_generator",
    "load_error_dataset_csv": "src.errors.error_generator",
    "save_error_dataset_csv": "src.errors.error_generator",
    "split_words": "src.errors.error_generator",
    "build_homophone_lookup": "src.errors.homophone_rules",
    "find_homophone_word_pairs": "src.errors.homophone_rules",
    "generate_homophone_word_variants": "src.errors.homophone_rules",
    "get_homophone_variants": "src.errors.homophone_rules",
    "get_substitution_cost": "src.errors.homophone_rules",
    "homophone_character_statistics": "src.errors.homophone_rules",
    "load_homophone_rules": "src.errors.homophone_rules",
}

__all__ = [
    "SUPPORTED_ERROR_TYPES",
    "build_homophone_lookup",
    "find_homophone_word_pairs",
    "find_split_overlap",
    "generate_error_dataset",
    "generate_homophone_word_variants",
    "generate_split_datasets",
    "generate_synthetic_error",
    "generate_synthetic_error_with_type",
    "get_homophone_variants",
    "get_substitution_cost",
    "homophone_character_statistics",
    "load_error_dataset_csv",
    "load_homophone_rules",
    "save_error_dataset_csv",
    "split_words",
]


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'src.errors' has no attribute '{name}'")
    return getattr(importlib.import_module(module_name), name)


def __dir__() -> list[str]:
    return list(__all__)
