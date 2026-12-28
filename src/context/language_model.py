"""Word n-gram language model training and probability calculation.

Supports bigram (n=2) and trigram (n=3) models with smoothing for ranking
Amharic spelling correction candidates in sentence context.

Owner: Keneni Asefa (Student ID: Ugr/30768/15)
"""

from __future__ import annotations

from collections import Counter

from src.data.tokenizer import tokenize

BOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"


def train_language_model(sentences: list[str], n: int = 2) -> dict:
    """Train a simple n-gram word language model from Amharic sentences.

    Args:
        sentences: List of clean Amharic sentence strings.
        n: N-gram order (2 for bigram, 3 for trigram).

    Returns:
        Dictionary containing ``n``, ``ngram_counts``, ``context_counts``,
        ``vocab``, and ``total_tokens``.

    Raises:
        ValueError: If ``n`` < 1 or ``sentences`` is not a list.
    """
    if not isinstance(sentences, list):
        raise TypeError("sentences must be a list of strings.")
    if n < 1:
        raise ValueError("n must be at least 1.")

    ngram_counts: Counter[tuple[str, ...]] = Counter()
    context_counts: Counter[tuple[str, ...]] = Counter()
    vocab: set[str] = set()
    total_tokens = 0

    for sentence in sentences:
        if not isinstance(sentence, str) or not sentence.strip():
            continue
        tokens = tokenize(sentence)
        if not tokens:
            continue

        vocab.update(tokens)
        total_tokens += len(tokens)

        padded = ([BOS_TOKEN] * (n - 1)) + tokens + [EOS_TOKEN]
        for idx in range(len(padded) - n + 1):
            ngram = tuple(padded[idx : idx + n])
            context = ngram[:-1]
            ngram_counts[ngram] += 1
            context_counts[context] += 1

    # TODO: Add Kneser-Ney or linear interpolation backoff (trigram -> bigram -> unigram)
    # once the 30,000+ word corpus is ready.
    return {
        "n": n,
        "ngram_counts": dict(ngram_counts),
        "context_counts": dict(context_counts),
        "vocab": vocab,
        "vocab_size": max(len(vocab), 1),
        "total_tokens": total_tokens,
    }


def calculate_ngram_probability(
    context: list[str],
    candidate: str,
    model: dict,
    smoothing: float = 1.0,
) -> float:
    """Calculate smoothed conditional probability P(candidate | context).

    Uses add-k (Laplace when ``smoothing=1.0``) smoothing to avoid zero
    probabilities on unseen n-grams.

    Args:
        context: Preceding context words (length ``n - 1`` is used).
        candidate: Candidate target word.
        model: Language model dictionary produced by :func:`train_language_model`.
        smoothing: Additive smoothing constant ``k`` (> 0).

    Returns:
        Smoothed conditional probability in (0.0, 1.0].

    Raises:
        ValueError: If ``candidate`` is empty or ``smoothing`` <= 0.
    """
    if not isinstance(candidate, str) or not candidate.strip():
        raise ValueError("candidate must be a non-empty string.")
    if not isinstance(model, dict) or "n" not in model:
        raise ValueError("model must be a valid language model dictionary.")
    if smoothing <= 0:
        raise ValueError("smoothing must be positive.")

    n = int(model["n"])
    required_context_len = max(n - 1, 0)
    if required_context_len == 0:
        context_tuple: tuple[str, ...] = ()
    else:
        trimmed = context[-required_context_len:]
        if len(trimmed) < required_context_len:
            trimmed = ([BOS_TOKEN] * (required_context_len - len(trimmed))) + trimmed
        context_tuple = tuple(trimmed)

    ngram_counts: dict = model.get("ngram_counts", {})
    context_counts: dict = model.get("context_counts", {})
    vocab_size = max(int(model.get("vocab_size", 1)), 1)

    ngram_count = ngram_counts.get(context_tuple + (candidate,), 0)
    context_count = context_counts.get(context_tuple, 0)

    return (ngram_count + smoothing) / (context_count + smoothing * vocab_size)
