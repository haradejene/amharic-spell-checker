"""Word n-gram language model training, persistence, and probability scoring.

Supports streaming training for unigram/bigram/trigram models with rare n-gram
pruning, interpolated backoff scoring (trigram -> bigram -> unigram), left and
right context scoring, and gzip JSON serialization (no pickle).

Owner: Keneni Asefa (Student ID: Ugr/30768/15)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from src.data.tokenizer import tokenize

BOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"
DEFAULT_OUTPUT_PATH = Path("data/processed/language_model.json.gz")
_FORMAT_VERSION = 1
_KEY_SEPARATOR = "\t"


def train_language_model(
    sentences: Iterable[str],
    n: int = 2,
    min_ngram_count: int = 1,
    min_unigram_count: int = 1,
) -> dict:
    """Train a word n-gram language model by streaming lines of text.

    Args:
        sentences: Iterable of Amharic sentence strings (e.g., a list or a
            streaming generator from :func:`src.data.data_loader.load_corpus`).
        n: Maximum n-gram order (1 for unigram, 2 for bigram, 3 for trigram).
        min_ngram_count: Minimum count required to retain an n-gram of order
            2 or higher (default 1 keeps all observed n-grams).
        min_unigram_count: Minimum count required to retain a unigram token
            (default 1 keeps all observed tokens).

    Returns:
        Dictionary containing ``n``, ``counts_by_order``,
        ``context_counts_by_order``, ``ngram_counts``, ``context_counts``,
        ``vocab``, ``vocab_size``, ``total_tokens``, ``total_unigrams``,
        ``min_ngram_count``, and ``min_unigram_count``.

    Raises:
        TypeError: If ``sentences`` is not a non-string iterable.
        ValueError: If ``n``, ``min_ngram_count``, or ``min_unigram_count`` < 1.
    """
    if isinstance(sentences, (str, bytes)) or not isinstance(sentences, Iterable):
        raise TypeError("sentences must be an iterable of strings.")
    if n < 1:
        raise ValueError("n must be at least 1.")
    if min_ngram_count < 1:
        raise ValueError("min_ngram_count must be at least 1.")
    if min_unigram_count < 1:
        raise ValueError("min_unigram_count must be at least 1.")

    raw_counts: dict[int, Counter[tuple[str, ...]]] = {
        order: Counter() for order in range(1, n + 1)
    }
    raw_context_counts: dict[int, Counter[tuple[str, ...]]] = {
        order: Counter() for order in range(2, n + 1)
    }
    total_tokens = 0
    total_unigrams = 0

    for sentence in sentences:
        if not isinstance(sentence, str) or not sentence.strip():
            continue
        tokens = tokenize(sentence)
        if not tokens:
            continue

        total_tokens += len(tokens)
        unigram_seq = tokens + [EOS_TOKEN]
        total_unigrams += len(unigram_seq)
        for token in unigram_seq:
            raw_counts[1][(token,)] += 1

        for order in range(2, n + 1):
            padded = ([BOS_TOKEN] * (order - 1)) + tokens + [EOS_TOKEN]
            order_counter = raw_counts[order]
            ctx_counter = raw_context_counts[order]
            for idx in range(len(padded) - order + 1):
                ngram = tuple(padded[idx : idx + order])
                order_counter[ngram] += 1
                ctx_counter[ngram[:-1]] += 1

    # Prune rare n-grams while keeping original unpruned context denominators
    # for surviving contexts so conditional probabilities remain properly scaled.
    counts_by_order: dict[int, dict[tuple[str, ...], int]] = {}
    context_counts_by_order: dict[int, dict[tuple[str, ...], int]] = {}

    kept_unigrams: dict[tuple[str, ...], int] = {
        ng: count
        for ng, count in raw_counts[1].items()
        if count >= min_unigram_count or ng[0] == EOS_TOKEN
    }
    counts_by_order[1] = kept_unigrams

    for order in range(2, n + 1):
        kept_ngrams = {
            ng: count
            for ng, count in raw_counts[order].items()
            if count >= min_ngram_count
        }
        surviving_contexts = {ng[:-1] for ng in kept_ngrams}
        kept_contexts = {
            ctx: raw_context_counts[order][ctx]
            for ctx in surviving_contexts
        }
        counts_by_order[order] = kept_ngrams
        context_counts_by_order[order] = kept_contexts

    vocab = {
        ng[0] for ng in kept_unigrams if ng[0] not in (BOS_TOKEN, EOS_TOKEN)
    }

    return {
        "n": n,
        "counts_by_order": counts_by_order,
        "context_counts_by_order": context_counts_by_order,
        "ngram_counts": counts_by_order[n],
        "context_counts": context_counts_by_order.get(n, {}),
        "vocab": vocab,
        "vocab_size": max(len(vocab), 1),
        "total_tokens": total_tokens,
        "total_unigrams": max(total_unigrams, 1),
        "min_ngram_count": min_ngram_count,
        "min_unigram_count": min_unigram_count,
    }


def _pad_context(context: list[str], required_len: int) -> tuple[str, ...]:
    """Return the last ``required_len`` context words, left-padded with BOS."""
    if required_len <= 0:
        return ()
    trimmed = context[-required_len:]
    if len(trimmed) < required_len:
        trimmed = ([BOS_TOKEN] * (required_len - len(trimmed))) + trimmed
    return tuple(trimmed)


def calculate_ngram_probability(
    context: list[str],
    candidate: str,
    model: dict,
    smoothing: float = 1.0,
) -> float:
    """Calculate smoothed conditional probability P(candidate | context).

    Uses hierarchical Bayesian/interpolated backoff from the highest order
    (trigram -> bigram -> unigram). For a given order ``k``, if context ``h``
    is observed with count ``c(h)``, the probability blends the conditional
    estimate ``c(h, w) / c(h)`` with the lower-order probability using
    ``smoothing`` as the prior strength:
    ``P_k(w | h) = (c(h, w) + alpha * P_{k-1}(w | h')) / (c(h) + alpha)``.
    When ``h`` is unseen, it backs off smoothly to ``P_{k-1}``.

    Args:
        context: Preceding context words.
        candidate: Candidate target word.
        model: Language model dictionary produced by :func:`train_language_model`
            or :func:`load_language_model`.
        smoothing: Positive smoothing strength (``alpha``).

    Returns:
        Conditional probability in (0.0, 1.0].

    Raises:
        ValueError: If ``candidate`` is empty, ``model`` is invalid, or
            ``smoothing`` <= 0.
    """
    if not isinstance(candidate, str) or not candidate.strip():
        raise ValueError("candidate must be a non-empty string.")
    if not isinstance(model, dict) or "n" not in model:
        raise ValueError("model must be a valid language model dictionary.")
    if smoothing <= 0:
        raise ValueError("smoothing must be positive.")

    n = max(int(model["n"]), 1)
    vocab_size = max(int(model.get("vocab_size", 1)), 1)
    counts_by_order = model.get("counts_by_order")
    context_counts_by_order = model.get("context_counts_by_order")

    if isinstance(counts_by_order, dict) and 1 in counts_by_order:
        unigram_counts: dict = counts_by_order.get(1, {})
        total_unigrams = max(
            int(model.get("total_unigrams", model.get("total_tokens", 0))), 1
        )
        # Base smoothed unigram probability (includes EOS in denominator).
        uni_count = unigram_counts.get((candidate,), 0)
        prob = (uni_count + smoothing) / (total_unigrams + smoothing * (vocab_size + 1))

        for order in range(2, n + 1):
            order_counts = counts_by_order.get(order, {})
            order_contexts = (
                context_counts_by_order.get(order, {})
                if isinstance(context_counts_by_order, dict)
                else {}
            )
            ctx_tuple = _pad_context(context, order - 1)
            ctx_count = order_contexts.get(ctx_tuple, 0)
            if ctx_count > 0:
                ngram_count = order_counts.get(ctx_tuple + (candidate,), 0)
                prob = (ngram_count + smoothing * prob) / (ctx_count + smoothing)

        return min(max(prob, 1e-15), 1.0)

    # Compatibility fallback for legacy minimal model dicts lacking counts_by_order.
    ngram_counts: dict = model.get("ngram_counts", {})
    context_counts: dict = model.get("context_counts", {})
    ctx_tuple = _pad_context(context, max(n - 1, 0))
    ngram_count = ngram_counts.get(ctx_tuple + (candidate,), 0)
    ctx_count = context_counts.get(ctx_tuple, 0)
    return (ngram_count + smoothing) / (ctx_count + smoothing * vocab_size)


def calculate_word_context_log_prob(
    sentence: list[str],
    word_index: int,
    candidate: str,
    model: dict,
    smoothing: float = 1.0,
    left_weight: float = 1.0,
    right_weight: float = 1.0,
) -> float:
    """Compute log-probability score using both left and right sentence context.

    For a bigram model (``n=2``), combines:
    - left:  ``log P(candidate | w_{i-1})``
    - right: ``log P(w_{i+1} | candidate)``

    For a trigram model (``n=3``), also includes ``P(w_{i+2} | candidate, w_{i+1})``.
    """
    n = max(int(model.get("n", 2)), 1)
    context_len = max(n - 1, 0)
    left_context = sentence[max(0, word_index - context_len) : word_index]
    left_prob = calculate_ngram_probability(
        left_context, candidate, model, smoothing=smoothing
    )
    score = left_weight * math.log(max(left_prob, 1e-15))

    if context_len > 0 and right_weight != 0.0:
        right_tokens = sentence[word_index + 1 :] + [EOS_TOKEN]
        steps = min(context_len, len(right_tokens))
        history = sentence[max(0, word_index - context_len + 1) : word_index] + [candidate]
        for step in range(steps):
            target = right_tokens[step]
            right_prob = calculate_ngram_probability(
                history[-context_len:], target, model, smoothing=smoothing
            )
            score += right_weight * math.log(max(right_prob, 1e-15))
            history.append(target)

    return score


def _serialize_count_map(counts: dict[tuple[str, ...], int]) -> dict[str, int]:
    """Encode tuple n-gram keys into compact tab-separated strings for JSON."""
    return {_KEY_SEPARATOR.join(key): int(val) for key, val in counts.items()}


def _deserialize_count_map(raw: dict[str, int]) -> dict[tuple[str, ...], int]:
    """Decode tab-separated JSON keys back into tuple n-gram keys."""
    return {
        (tuple(key.split(_KEY_SEPARATOR)) if key else ()): int(val)
        for key, val in raw.items()
    }


def save_language_model(model: dict, file_path: str | Path) -> Path:
    """Save a trained language model as UTF-8 gzipped JSON (no pickle).

    Args:
        model: Language model dictionary from :func:`train_language_model`.
        file_path: Destination ``.json.gz`` file path.

    Returns:
        Path to the saved model file.
    """
    if not isinstance(model, dict) or "n" not in model:
        raise ValueError("model must be a valid language model dictionary.")

    destination = Path(file_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    n = int(model["n"])
    counts_by_order = model.get("counts_by_order") or {n: model.get("ngram_counts", {})}
    context_counts_by_order = model.get("context_counts_by_order") or (
        {n: model.get("context_counts", {})} if n >= 2 else {}
    )

    payload = {
        "format_version": _FORMAT_VERSION,
        "n": n,
        "vocab_size": int(model.get("vocab_size", 1)),
        "total_tokens": int(model.get("total_tokens", 0)),
        "total_unigrams": int(model.get("total_unigrams", model.get("total_tokens", 0))),
        "min_ngram_count": int(model.get("min_ngram_count", 1)),
        "min_unigram_count": int(model.get("min_unigram_count", 1)),
        "counts_by_order": {
            str(order): _serialize_count_map(counts)
            for order, counts in sorted(counts_by_order.items())
        },
        "context_counts_by_order": {
            str(order): _serialize_count_map(counts)
            for order, counts in sorted(context_counts_by_order.items())
        },
    }

    with gzip.open(destination, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))

    return destination


def load_language_model(file_path: str | Path) -> dict:
    """Load a language model saved by :func:`save_language_model`.

    Args:
        file_path: Path to the ``.json.gz`` language model file.

    Returns:
        Language model dictionary compatible with :func:`calculate_ngram_probability`.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Language model file not found: {file_path}")

    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict) or "n" not in payload or "counts_by_order" not in payload:
        raise ValueError(f"Invalid language model JSON structure: {file_path}")

    n = int(payload["n"])
    counts_by_order = {
        int(order): _deserialize_count_map(raw_counts)
        for order, raw_counts in payload["counts_by_order"].items()
    }
    raw_contexts = payload.get("context_counts_by_order", {})
    context_counts_by_order = {
        int(order): _deserialize_count_map(raw_counts)
        for order, raw_counts in raw_contexts.items()
    }
    unigrams = counts_by_order.get(1, {})
    vocab = {ng[0] for ng in unigrams if ng and ng[0] not in (BOS_TOKEN, EOS_TOKEN)}

    return {
        "n": n,
        "counts_by_order": counts_by_order,
        "context_counts_by_order": context_counts_by_order,
        "ngram_counts": counts_by_order.get(n, {}),
        "context_counts": context_counts_by_order.get(n, {}),
        "vocab": vocab,
        "vocab_size": max(int(payload.get("vocab_size", len(vocab))), 1),
        "total_tokens": int(payload.get("total_tokens", 0)),
        "total_unigrams": max(int(payload.get("total_unigrams", payload.get("total_tokens", 0))), 1),
        "min_ngram_count": int(payload.get("min_ngram_count", 1)),
        "min_unigram_count": int(payload.get("min_unigram_count", 1)),
    }


def _configure_utf8_stdout() -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: stream train split and save a gzip JSON language model."""
    from src.data.data_loader import load_corpus

    parser = argparse.ArgumentParser(
        description="Train and save an Amharic n-gram language model (gzip JSON)."
    )
    parser.add_argument("--n", type=int, default=2, help="N-gram order (default: 2).")
    parser.add_argument(
        "--limit-lines",
        type=int,
        default=200000,
        help="Maximum training lines to stream from train.txt (default: 200000).",
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=2,
        help="Minimum count to keep n-grams of order >= 2 (default: 2).",
    )
    parser.add_argument(
        "--min-unigram-count",
        type=int,
        default=1,
        help="Minimum count to keep unigrams (default: 1).",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help=f"Output gzip JSON path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    args = parser.parse_args(argv)

    _configure_utf8_stdout()
    print(f"Training {args.n}-gram language model (limit_lines={args.limit_lines})...")
    lines = load_corpus("train", limit=args.limit_lines)
    model = train_language_model(
        lines,
        n=args.n,
        min_ngram_count=args.min_count,
        min_unigram_count=args.min_unigram_count,
    )
    saved_path = save_language_model(model, args.output)
    size_bytes = saved_path.stat().st_size

    print(f"Total word tokens: {model['total_tokens']:,}")
    print(f"Vocabulary size (kept unigrams): {model['vocab_size']:,}")
    for order in range(1, args.n + 1):
        print(f"  order-{order} entries kept: {len(model['counts_by_order'][order]):,}")
    print(f"Saved to: {saved_path} ({size_bytes:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
