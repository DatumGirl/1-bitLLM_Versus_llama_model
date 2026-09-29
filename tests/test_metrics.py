"""Behavioural tests for the pure metric functions."""

import math

import numpy as np
import pytest

from llm_compare import metrics


def test_perplexity_of_uniform_guess_equals_vocabulary_size():
    vocab = 50
    assert metrics.perplexity(nll_sum=10 * math.log(vocab), token_count=10) == pytest.approx(vocab)


def test_perplexity_rejects_zero_tokens():
    with pytest.raises(ValueError, match="0 tokens"):
        metrics.perplexity(nll_sum=1.0, token_count=0)


def test_bits_per_byte_converts_nats_to_bits():
    assert metrics.bits_per_byte(nll_sum=math.log(2) * 8, byte_count=4) == pytest.approx(2.0)


def test_bits_per_byte_rejects_zero_bytes():
    with pytest.raises(ValueError):
        metrics.bits_per_byte(nll_sum=1.0, byte_count=0)


def test_weight_storage_mixes_ternary_and_full_precision_widths():
    # 8 ternary weights at 2 bits + 4 bf16 weights at 16 bits = 2 + 8 bytes
    assert metrics.weight_storage_bytes(8, 4, ternary_bits=2.0, other_bits=16.0) == 10.0


def test_ternary_fractions_of_pure_ternary_layer_have_no_other():
    fractions = metrics.ternary_fractions(np.array([-1.0, 0.0, 0.0, 1.0]))
    assert fractions == pytest.approx({"-1": 0.25, "0": 0.5, "1": 0.25, "other": 0.0})


def test_ternary_fractions_of_continuous_layer_are_mostly_other():
    fractions = metrics.ternary_fractions(np.array([0.13, -0.42, 0.0, 2.5]))
    assert fractions["other"] == pytest.approx(0.75)


def test_ternary_fractions_rejects_empty():
    with pytest.raises(ValueError):
        metrics.ternary_fractions(np.array([]))


def test_normalized_histogram_is_a_probability_distribution():
    histogram = metrics.normalized_histogram(np.array([-2.0, -1.0, 1.0, 2.0]), bins=4, value_range=3.0)
    assert sum(histogram["counts"]) == pytest.approx(1.0)
    assert len(histogram["edges"]) == 5


def test_normalized_histogram_shares_count_out_of_range_weights():
    # mean |w| = 3.25, so the 10.0 outlier lands at ~3.1, outside ±2
    histogram = metrics.normalized_histogram(np.array([1.0, 1.0, 1.0, 10.0]), bins=4, value_range=2.0)
    assert sum(histogram["counts"]) == pytest.approx(0.75)


def test_normalized_histogram_rejects_all_zero_weights():
    with pytest.raises(ValueError):
        metrics.normalized_histogram(np.zeros(3), bins=3, value_range=1.0)


def test_choose_answer_picks_highest_log_prob():
    assert metrics.choose_answer([-5.0, -1.0, -3.0]) == 1


def test_choose_answer_rejects_empty():
    with pytest.raises(ValueError):
        metrics.choose_answer([])


def test_length_normalization_can_flip_the_winner():
    logprobs, lengths = [-4.0, -6.0], [2, 12]
    assert metrics.choose_answer(logprobs) == 0
    assert metrics.choose_answer(metrics.length_normalized(logprobs, lengths)) == 1


def test_length_normalized_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        metrics.length_normalized([-1.0], [1, 2])


def test_length_normalized_rejects_zero_length_choice():
    with pytest.raises(ValueError):
        metrics.length_normalized([-1.0], [0])


def test_accuracy_counts_matches():
    assert metrics.accuracy([0, 1, 2, 3], [0, 1, 0, 0]) == 0.5


def test_accuracy_rejects_mismatched_lists():
    with pytest.raises(ValueError):
        metrics.accuracy([0], [0, 1])


def test_summarize_timings_uses_median():
    summary = metrics.summarize_timings([3.0, 1.0, 100.0])
    assert (summary.median_s, summary.min_s, summary.max_s) == (3.0, 1.0, 100.0)


def test_summarize_timings_rejects_empty():
    with pytest.raises(ValueError):
        metrics.summarize_timings([])


def test_tokens_per_second_rejects_non_positive_time():
    with pytest.raises(ValueError):
        metrics.tokens_per_second(10, 0.0)


def test_standard_error_shrinks_with_sample_size():
    assert metrics.binomial_standard_error(0.5, 100) == pytest.approx(0.05)
    assert metrics.binomial_standard_error(0.5, 400) == pytest.approx(0.025)


def test_standard_error_rejects_empty_sample():
    with pytest.raises(ValueError):
        metrics.binomial_standard_error(0.5, 0)
