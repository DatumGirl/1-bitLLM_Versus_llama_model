"""Pure metric computations. No torch, no I/O - everything here is unit-testable."""

import math
import statistics
from dataclasses import dataclass

import numpy as np

BITS_PER_BYTE = 8
TERNARY_VALUES = (-1.0, 0.0, 1.0)


@dataclass(frozen=True)
class TimingSummary:
    """Median/min/max of repeated wall-clock measurements, in seconds."""

    median_s: float
    min_s: float
    max_s: float


def perplexity(nll_sum: float, token_count: int) -> float:
    """Exponentiated mean negative log-likelihood per token.

    Raises:
        ValueError: If no tokens were scored.
    """
    if token_count <= 0:
        raise ValueError(f"cannot compute perplexity over {token_count} tokens")
    return math.exp(nll_sum / token_count)


def bits_per_byte(nll_sum: float, byte_count: int) -> float:
    """Tokenizer-independent compression score: total NLL in bits / UTF-8 bytes.

    Raises:
        ValueError: If byte_count is not positive.
    """
    if byte_count <= 0:
        raise ValueError(f"cannot compute bits-per-byte over {byte_count} bytes")
    return nll_sum / math.log(2) / byte_count


def weight_storage_bytes(
    ternary_params: int, other_params: int, ternary_bits: float, other_bits: float
) -> float:
    """Bytes needed to store the weights at the given bit widths."""
    return (ternary_params * ternary_bits + other_params * other_bits) / BITS_PER_BYTE


def ternary_fractions(weights: np.ndarray) -> dict[str, float]:
    """Share of weights equal to -1, 0 and +1, plus anything else.

    A true BitNet layer has ``other == 0``; a full-precision layer is almost
    entirely ``other``.

    Raises:
        ValueError: If weights is empty.
    """
    if weights.size == 0:
        raise ValueError("cannot compute ternary fractions of an empty weight array")
    flat = weights.ravel()
    fractions = {str(int(v)): float(np.mean(flat == v)) for v in TERNARY_VALUES}
    fractions["other"] = 1.0 - sum(fractions.values())
    return fractions


def normalized_histogram(weights: np.ndarray, bins: int, value_range: float) -> dict[str, list[float]]:
    """Histogram of weights divided by their mean absolute value.

    Normalising by mean |w| puts a ternary layer and a bf16 layer on the same
    axis, which is exactly how BitNet's absmean quantiser sees the weights.
    Only values within ``±value_range`` get a bin, but shares are taken over
    *all* weights, so the rare outliers are not silently re-weighted in.

    Raises:
        ValueError: If weights is empty or all zero.
    """
    scale = float(np.mean(np.abs(weights))) if weights.size else 0.0
    if scale == 0.0:
        raise ValueError("cannot normalise an empty or all-zero weight array")
    counts, edges = np.histogram(weights.ravel() / scale, bins=bins, range=(-value_range, value_range))
    return {"counts": (counts / weights.size).tolist(), "edges": edges.tolist()}


def choose_answer(choice_logprobs: list[float]) -> int:
    """Index of the highest-scoring choice.

    Raises:
        ValueError: If there are no choices.
    """
    if not choice_logprobs:
        raise ValueError("cannot choose an answer from zero choices")
    return int(np.argmax(choice_logprobs))


def length_normalized(choice_logprobs: list[float], choice_byte_lengths: list[int]) -> list[float]:
    """Divide each choice's log-prob by its byte length (lm-eval's ``acc_norm``).

    Raises:
        ValueError: If the lists differ in length or any length is non-positive.
    """
    if len(choice_logprobs) != len(choice_byte_lengths):
        raise ValueError(
            f"{len(choice_logprobs)} log-probs but {len(choice_byte_lengths)} lengths"
        )
    if any(n <= 0 for n in choice_byte_lengths):
        raise ValueError(f"choice byte lengths must be positive, got {choice_byte_lengths}")
    return [lp / n for lp, n in zip(choice_logprobs, choice_byte_lengths)]


def accuracy(predictions: list[int], labels: list[int]) -> float:
    """Fraction of predictions equal to their label.

    Raises:
        ValueError: If the lists are empty or differ in length.
    """
    if not labels or len(predictions) != len(labels):
        raise ValueError(f"need equal, non-empty lists; got {len(predictions)} vs {len(labels)}")
    return sum(p == y for p, y in zip(predictions, labels)) / len(labels)


def summarize_timings(durations_s: list[float]) -> TimingSummary:
    """Collapse repeated timings into median/min/max.

    Raises:
        ValueError: If no timings were recorded.
    """
    if not durations_s:
        raise ValueError("no timings to summarise")
    return TimingSummary(
        median_s=statistics.median(durations_s), min_s=min(durations_s), max_s=max(durations_s)
    )


def tokens_per_second(token_count: int, seconds: float) -> float:
    """Throughput; decode-only when prefill time has already been subtracted.

    Raises:
        ValueError: If seconds is not positive.
    """
    if seconds <= 0:
        raise ValueError(f"elapsed time must be positive, got {seconds}")
    return token_count / seconds


def binomial_standard_error(proportion: float, sample_size: int) -> float:
    """Standard error of an accuracy measured on ``sample_size`` independent questions.

    Raises:
        ValueError: If sample_size is not positive or proportion is outside [0, 1].
    """
    if sample_size <= 0 or not 0.0 <= proportion <= 1.0:
        raise ValueError(f"need sample_size > 0 and proportion in [0, 1]; got {sample_size}, {proportion}")
    return math.sqrt(proportion * (1.0 - proportion) / sample_size)
