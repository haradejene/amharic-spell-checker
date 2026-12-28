"""Homophone rules and synthetic spelling error generation package."""

from src.errors.error_generator import generate_error_dataset, generate_synthetic_error
from src.errors.homophone_rules import get_homophone_variants, load_homophone_rules

__all__ = [
    "generate_error_dataset",
    "generate_synthetic_error",
    "get_homophone_variants",
    "load_homophone_rules",
]
