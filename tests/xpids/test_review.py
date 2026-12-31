"""Tests for reviewed removal, with verdicts and rankings small enough to follow by hand."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("numpy")

from xpids.attribution.units import TrainingUnit, UnitKind  # noqa: E402
from xpids.review import ReviewLog, SimulatedAnalyst, interleaved, review  # noqa: E402

UNITS = [TrainingUnit(name, UnitKind.PROCESS_TREE, frozenset([name])) for name in "abcde"]
OWN = {"a": 5.0, "b": 1.0, "c": 3.0, "d": 2.0, "e": 0.0}


def follow_up(confirmed):
    """``b`` moves to the front once ``c`` has been confirmed."""
    return {**OWN, "b": 9.0} if "c" in confirmed else OWN


def test_a_fixed_order_inspects_the_highest_scores_and_keeps_the_confirmed():
    log = review(UNITS, lambda _: OWN, {"c", "b"}, 3)
    assert log == ReviewLog(("a", "c", "d"), ("c",))
    assert log.plan("own").removed == ("c",)


def test_a_confirmation_changes_what_is_inspected_next():
    assert review(UNITS, follow_up, {"c", "b"}, 3) == ReviewLog(("a", "c", "b"), ("c", "b"))


def test_scores_are_asked_for_at_the_start_and_after_each_confirmation_only():
    seen = []

    def spy(confirmed):
        seen.append(confirmed)
        return follow_up(confirmed)

    review(UNITS, spy, {"c", "b"}, 5)
    assert seen == [frozenset(), frozenset("c"), frozenset("cb")]


def test_scores_of_confirmed_units_are_not_required():
    def without_confirmed(confirmed):
        return {u: s for u, s in follow_up(confirmed).items() if u not in confirmed}

    assert review(UNITS, without_confirmed, {"a", "c"}, 4) == review(UNITS, follow_up, {"a", "c"}, 4)


def test_ties_go_to_the_earlier_unit_and_a_full_budget_inspects_everything():
    log = review(UNITS, lambda _: dict.fromkeys("abcde", 0.0), set(), 5)
    assert log == ReviewLog(tuple("abcde"), ())


def test_no_budget_inspects_nothing():
    assert review(UNITS, follow_up, {"a"}, 0) == ReviewLog((), ())


@pytest.mark.parametrize("budget", [-1, 6])
def test_impossible_budgets_are_rejected(budget):
    with pytest.raises(ValueError, match="budget"):
        review(UNITS, follow_up, set(), budget)


def test_a_log_counts_what_was_found_and_not_what_was_wrongly_confirmed():
    log = ReviewLog(("a", "c", "d", "b"), ("c", "d", "b"))
    attacks = {"c", "b", "e"}
    assert log.found_after(attacks) == [0, 1, 1, 2]
    assert log.to_row(attacks) == {"inspected": 4.0, "confirmed": 3.0, "found": 2.0, "found_share": 2 / 3}
    assert math.isnan(log.to_row(set())["found_share"])


def test_an_analyst_without_errors_confirms_the_attacks():
    assert SimulatedAnalyst().confirmed_units(UNITS, {"b", "d"}) == {"b", "d"}


def test_an_analyst_who_is_always_wrong_confirms_the_rest():
    assert SimulatedAnalyst(1.0, 1.0).confirmed_units(UNITS, {"b", "d"}) == {"a", "c", "e"}


def test_error_rates_hold_over_many_units():
    units = [TrainingUnit(str(i), UnitKind.PROCESS_TREE, frozenset([str(i)])) for i in range(20000)]
    attacks = {str(i) for i in range(10000)}
    confirmed = SimulatedAnalyst(0.2, 0.1, seed=3).confirmed_units(units, attacks)
    assert len(confirmed & attacks) / 10000 == pytest.approx(0.8, abs=0.02)
    assert len(confirmed - attacks) / 10000 == pytest.approx(0.1, abs=0.02)


def test_verdicts_depend_on_the_seed_only():
    analyst = SimulatedAnalyst(0.5, 0.5, seed=1)
    assert analyst.confirmed_units(UNITS, {"a"}) == analyst.confirmed_units(UNITS, {"a"})
    verdicts = {SimulatedAnalyst(0.5, 0.5, seed=s).confirmed_units(UNITS, {"a"}) for s in range(10)}
    assert len(verdicts) > 1


@pytest.mark.parametrize("rates", [(-0.1, 0.0), (0.0, 1.1)])
def test_impossible_error_rates_are_rejected(rates):
    with pytest.raises(ValueError, match="between 0 and 1"):
        SimulatedAnalyst(*rates)


def test_interleaving_alternates_and_skips_what_is_already_listed():
    first = {"a": 5, "b": 4, "c": 3, "d": 2, "e": 1}
    second = {"e": 5, "a": 4, "d": 3, "c": 2, "b": 1}
    scores = interleaved(first, second, UNITS)
    assert sorted(scores, key=scores.__getitem__, reverse=True) == ["a", "e", "b", "c", "d"]


def test_interleaving_a_ranking_with_itself_keeps_it():
    scores = interleaved(OWN, OWN, UNITS)
    assert sorted(scores, key=scores.__getitem__, reverse=True) == sorted(OWN, key=OWN.__getitem__, reverse=True)
