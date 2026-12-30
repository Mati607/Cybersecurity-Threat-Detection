"""Tests for the break-even prior, on changes whose answer is known by hand."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from xpids.tradeoff import bootstrap_break_even, break_even_prior  # noqa: E402


@pytest.mark.parametrize(
    "contaminated, clean, expected",
    [
        (0.3, -0.1, 0.25),
        (0.1, -0.1, 0.5),
        (0.1, 0.0, 0.0),
        (0.1, 0.2, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, -0.1, math.inf),
        (-0.1, -0.1, math.inf),
        (-0.1, 0.2, math.inf),
    ],
)
def test_break_even_prior(contaminated, clean, expected):
    assert break_even_prior(contaminated, clean) == pytest.approx(expected)


def test_the_expected_change_is_zero_at_the_break_even_prior():
    prior = break_even_prior(0.07, -0.02)
    assert prior * 0.07 + (1 - prior) * -0.02 == pytest.approx(0.0)


def test_identical_seeds_leave_no_uncertainty():
    result = bootstrap_break_even([0.3] * 4, [-0.1] * 4, resamples=50)
    assert (result.prior, result.low, result.high) == pytest.approx((0.25, 0.25, 0.25))
    assert result.never_fraction == 0.0


def test_seeds_are_resampled_as_pairs():
    # Every seed has a break-even prior of 1/2, which holds for any mix of them only if pairs stay together.
    result = bootstrap_break_even([0.1, 0.4, 0.9], [-0.1, -0.4, -0.9], resamples=200)
    assert (result.low, result.high) == pytest.approx((0.5, 0.5))


def test_an_uncertain_gain_gives_an_unbounded_interval():
    result = bootstrap_break_even([0.5, -0.4], [-0.1, -0.1], resamples=400)
    assert result.prior == pytest.approx(0.1 / 0.15)
    assert math.isinf(result.high)
    assert result.to_dict()["high"] is None
    # Only drawing the second seed twice (probability 1/4) leaves no gain.
    assert result.never_fraction == pytest.approx(0.25, abs=0.07)


def test_the_interval_is_reproducible_and_contains_the_estimate():
    rng = np.random.default_rng(1)
    contaminated, clean = rng.normal(0.1, 0.03, 10), rng.normal(-0.04, 0.02, 10)
    first = bootstrap_break_even(contaminated.tolist(), clean.tolist())
    assert first == bootstrap_break_even(contaminated.tolist(), clean.tolist())
    assert first.low < first.prior < first.high


@pytest.mark.parametrize(
    "contaminated, clean, options",
    [([], [], {}), ([0.1], [0.1, 0.2], {}), ([0.1], [0.1], {"level": 1.0}), ([0.1], [0.1], {"resamples": 0})],
)
def test_impossible_requests_are_rejected(contaminated, clean, options):
    with pytest.raises(ValueError):
        bootstrap_break_even(contaminated, clean, **options)
