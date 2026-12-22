"""Tests for paired comparisons, with hand-enumerated sign-flip p-values."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from xpids.paired import MAX_EXACT_PAIRS, paired_comparison, sign_flip_p_value  # noqa: E402


def test_same_sign_differences_reach_the_smallest_p_value():
    # only +++ and --- have |sum| >= 6: 2 of 8 assignments
    assert sign_flip_p_value([1.0, 2.0, 3.0]) == pytest.approx(0.25)
    assert sign_flip_p_value([0.1] * 6) == pytest.approx(2 / 64)


def test_p_value_by_enumeration_with_mixed_signs():
    # observed |1 + 2 - 4| = 1; the eight absolute sums of (1, 2, 4) are 7, 1, 3, 5, each twice: all are >= 1
    assert sign_flip_p_value([1.0, 2.0, -4.0]) == 1.0
    # observed |-1 + 2 + 4| = 5; sums of at least 5 are 7 and 5, each twice
    assert sign_flip_p_value([-1.0, 2.0, 4.0]) == pytest.approx(0.5)


def test_p_value_ignores_order_sign_and_scale():
    values = [0.3, -0.1, 0.25, 0.4]
    expected = sign_flip_p_value(values)
    assert sign_flip_p_value(values[::-1]) == expected
    assert sign_flip_p_value([-v for v in values]) == expected
    assert sign_flip_p_value([1e-6 * v for v in values]) == expected


def test_no_difference_gives_p_value_one():
    assert sign_flip_p_value([0.0, 0.0, 0.0]) == 1.0


def test_p_values_are_valid_under_the_null():
    # over all sign patterns of fixed magnitudes, P(p <= alpha) must not exceed alpha
    magnitudes = np.array([0.5, 1.0, 1.7, 2.2, 3.1])
    signs = np.array(np.meshgrid(*[[1, -1]] * 5)).reshape(5, -1).T
    p_values = np.array([sign_flip_p_value(s * magnitudes) for s in signs])
    for alpha in (1 / 16, 0.1, 0.25, 0.5):
        assert np.mean(p_values <= alpha) <= alpha


def test_comparison_counts_wins_losses_and_ties():
    got = paired_comparison([0.5, 0.75, 0.25, 0.5], [0.25, 0.5, 0.5, 0.5])
    assert (got.pairs, got.wins, got.losses) == (4, 2, 1)
    assert got.mean_difference == pytest.approx(0.0625)
    # differences 0.25, 0.25, -0.25, 0: squared deviations 0.03515625 * 2 + 0.09765625 + 0.00390625 = 0.171875
    assert got.std_difference == pytest.approx((0.171875 / 3) ** 0.5)
    # |sum| = 0.25 is the smallest absolute sum three quarters can have
    assert got.p_value == 1.0
    assert got.to_dict()["wins"] == 2


def test_single_pair_has_no_spread():
    got = paired_comparison([1.0], [0.0])
    assert (got.std_difference, got.p_value) == (0.0, 1.0)


@pytest.mark.parametrize("a, b", [([1.0], [1.0, 2.0]), ([float("nan")], [1.0]), ([], [])])
def test_rejects_unpaired_undefined_and_empty_input(a, b):
    with pytest.raises(ValueError):
        paired_comparison(a, b)


def test_rejects_more_pairs_than_the_exact_test_enumerates():
    with pytest.raises(ValueError):
        sign_flip_p_value([1.0] * (MAX_EXACT_PAIRS + 1))
