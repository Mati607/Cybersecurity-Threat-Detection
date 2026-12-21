"""Tests for choosing attribution hyper-parameters on fitting subsets and scoring them on held-out ones."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution import AttributionMatrix  # noqa: E402
from xpids.attribution.datamodels import LinearDatamodelingScore, SubsetDesign, SubsetOutputs  # noqa: E402
from xpids.attribution.selection import (  # noqa: E402
    CandidateFamily,
    Criterion,
    bootstrap_choice_frequency,
    choose,
    pooled_choice,
    selection_outcome,
)

UNITS = ("a", "b", "c")
# Each subset leaves out exactly one unit: a, then b, then c.
LEAVE_ONE_OUT = np.array([[False, True, True], [True, False, True], [True, True, False]])


def outputs(scores, masks=LEAVE_ONE_OUT) -> SubsetOutputs:
    """One target, one seed, the given retrained scores per subset."""
    design = SubsetDesign(UNITS, masks, 2 / 3, 0)
    return SubsetOutputs(design, ("t",), (0,), np.array(scores, dtype=float).reshape(1, -1, 1), 0.0)


def matrix(deltas) -> AttributionMatrix:
    """An estimate with the given per-unit deltas for the single target."""
    return AttributionMatrix(UNITS, ("t",), np.zeros(1), np.array(deltas, dtype=float).reshape(-1, 1))


# The additive prediction for the subset without unit u is delta[u], so on
# LEAVE_ONE_OUT the predictions are the deltas themselves, in unit order.
MATRICES = {"x": matrix([1, 2, 3]), "y": matrix([3, 2, 1]), "z": matrix([1, 3, 2])}
FAMILY = CandidateFamily("toy", ("x", "y", "z"))
FIT = outputs([0.1, 0.2, 0.3])
HELD_OUT = outputs([0.3, 0.2, 0.1])


def test_choose_takes_the_highest_finite_value_and_breaks_ties_by_order():
    assert choose({"a": 0.5, "b": 0.5, "c": 0.4}, ("b", "a", "c")) == "b"
    assert choose({"a": 0.5, "b": 0.5}, ("a", "b")) == "a"
    assert choose({"a": math.nan, "b": -0.2}, ("a", "b")) == "b"
    assert choose({"b": 0.1}, ("a", "b")) == "b"
    with pytest.raises(ValueError):
        choose({"a": math.nan}, ("a",))


def test_family_rejects_empty_and_repeated_candidates():
    with pytest.raises(ValueError):
        CandidateFamily("f", ())
    with pytest.raises(ValueError):
        CandidateFamily("f", ("a", "a"))


def test_criterion_reads_the_selected_field():
    score = LinearDatamodelingScore(subsets=4, targets=2, finite_targets=2, mean=0.25, aggregate=0.75)
    assert Criterion.MEAN.value_of(score) == 0.25
    assert Criterion.AGGREGATE.value_of(score) == 0.75


def test_outcome_by_hand():
    outcome = selection_outcome(FAMILY, MATRICES, FIT, HELD_OUT)
    # Spearman of (1, 2, 3), (3, 2, 1) and (1, 3, 2) against (1, 2, 3): 1, -1 and 0.5.
    assert outcome.fit == pytest.approx({"x": 1.0, "y": -1.0, "z": 0.5})
    # Against (3, 2, 1) every sign flips.
    assert outcome.held_out == pytest.approx({"x": -1.0, "y": 1.0, "z": -0.5})
    assert outcome.chosen == "x"
    assert outcome.oracle == "y"
    assert outcome.chosen_fit == pytest.approx(1.0)
    assert outcome.chosen_held_out == pytest.approx(-1.0)
    assert outcome.optimism == pytest.approx(2.0)
    assert outcome.regret == pytest.approx(2.0)
    assert outcome.rank_agreement() == pytest.approx(-1.0)
    record = outcome.to_dict()
    assert record["chosen"] == "x" and record["regret"] == pytest.approx(2.0)


def test_scoring_on_the_fitting_subsets_has_no_optimism_or_regret():
    outcome = selection_outcome(FAMILY, MATRICES, FIT, FIT)
    assert outcome.chosen == outcome.oracle == "x"
    assert outcome.optimism == 0.0
    assert outcome.regret == 0.0
    assert outcome.rank_agreement() == pytest.approx(1.0)


def test_aggregate_criterion_matches_mean_for_a_single_target():
    by_mean = selection_outcome(FAMILY, MATRICES, FIT, HELD_OUT, Criterion.MEAN)
    by_aggregate = selection_outcome(FAMILY, MATRICES, FIT, HELD_OUT, Criterion.AGGREGATE)
    assert by_mean.fit == pytest.approx(by_aggregate.fit)
    assert by_aggregate.chosen == "x"


def test_pooled_choice_uses_the_mean_over_seeds():
    per_seed = [{"a": 0.2, "b": 0.4}, {"a": 0.6, "b": 0.3}]
    # Means 0.4 and 0.35, although b wins on the first seed.
    assert pooled_choice(per_seed, ("a", "b")) == "a"
    assert pooled_choice([{"a": math.nan, "b": 0.1}, {"a": 0.9, "b": 0.1}], ("a", "b")) == "b"
    with pytest.raises(ValueError):
        pooled_choice([], ("a",))


def test_bootstrap_counts_choices_over_decided_resamples():
    result = bootstrap_choice_frequency(FAMILY, MATRICES, FIT, resamples=200, seed=3)
    # Whenever a resample holds two distinct subsets, x orders them exactly
    # like the retrained scores and y exactly the other way, so x always wins;
    # a resample of one repeated subset has constant scores and no finite LDS.
    assert result.frequencies["x"] == 1.0
    assert result.frequencies["y"] == result.frequencies["z"] == 0.0
    assert result.resamples == 200
    # Three identical draws out of three subsets: probability 3 / 27.
    assert 0 < result.undecided < 50
    assert result.to_dict()["undecided"] == result.undecided


def test_bootstrap_is_deterministic_per_seed_and_validates_its_count():
    first = bootstrap_choice_frequency(FAMILY, MATRICES, FIT, resamples=20, seed=5)
    again = bootstrap_choice_frequency(FAMILY, MATRICES, FIT, resamples=20, seed=5)
    assert first == again
    with pytest.raises(ValueError):
        bootstrap_choice_frequency(FAMILY, MATRICES, FIT, resamples=0, seed=5)


def test_bootstrap_frequencies_sum_to_one_when_choices_vary():
    rng = np.random.default_rng(0)
    masks = np.tile(LEAVE_ONE_OUT, (4, 1))
    noisy = outputs(rng.normal(size=12), masks)
    result = bootstrap_choice_frequency(FAMILY, MATRICES, noisy, resamples=100, seed=1)
    assert sum(result.frequencies.values()) == pytest.approx(1.0)
    assert sum(f > 0 for f in result.frequencies.values()) >= 2
