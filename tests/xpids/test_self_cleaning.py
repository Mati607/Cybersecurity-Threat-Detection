"""Tests for removal in rounds, on scores that change once the masking units are gone."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")

from xpids.attribution.units import TrainingUnit, UnitKind  # noqa: E402
from xpids.self_cleaning import RoundedRemoval, clean_in_rounds, round_sizes  # noqa: E402

UNITS = [TrainingUnit(name, UnitKind.PROCESS_TREE, frozenset([name])) for name in "abcde"]


def masked(removed):
    """``b`` looks ordinary until ``a``, which behaves like it, has been removed."""
    scores = {"a": 5.0, "b": 1.0, "c": 3.0, "d": 2.0, "e": 0.0}
    return {**scores, "b": 9.0} if "a" in removed else scores


@pytest.mark.parametrize(
    "budget, per_round, expected", [(0, 3, []), (6, 3, [3, 3]), (7, 3, [3, 3, 1]), (2, 5, [2])]
)
def test_round_sizes_add_up_to_the_budget(budget, per_round, expected):
    assert round_sizes(budget, per_round) == expected


@pytest.mark.parametrize("budget, per_round", [(-1, 1), (3, 0)])
def test_impossible_rounds_are_rejected(budget, per_round):
    with pytest.raises(ValueError):
        round_sizes(budget, per_round)


def test_one_round_uses_the_first_scores_only():
    assert clean_in_rounds(UNITS, masked, 2, 2).rounds == (("a", "c"),)


def test_a_second_round_finds_the_unit_the_first_one_unmasks():
    assert clean_in_rounds(UNITS, masked, 2, 1).rounds == (("a",), ("b",))


def test_scores_are_asked_for_once_per_round_with_everything_removed_so_far():
    seen = []

    def spy(removed):
        seen.append(removed)
        return masked(removed)

    clean_in_rounds(UNITS, spy, 3, 2)
    assert seen == [frozenset(), frozenset("ac")]


def test_scores_of_removed_units_are_ignored_and_not_required():
    def without_removed(removed):
        return {u: s for u, s in masked(removed).items() if u not in removed}

    assert clean_in_rounds(UNITS, without_removed, 4, 1) == clean_in_rounds(UNITS, masked, 4, 1)


def test_ties_go_to_the_earlier_unit():
    assert clean_in_rounds(UNITS, lambda _: dict.fromkeys("abcde", 1.0), 3, 2).rounds == (("a", "b"), ("c",))


def test_an_empty_budget_scores_and_removes_nothing():
    def fail(removed):
        raise AssertionError("no round should be scored")

    assert clean_in_rounds(UNITS, fail, 0, 1).rounds == ()


def test_the_window_cannot_be_emptied():
    with pytest.raises(ValueError, match="below the number of units"):
        clean_in_rounds(UNITS, masked, 5, 1)


def test_the_plan_lists_units_in_removal_order():
    plan = RoundedRemoval((("c", "a"), ("b",))).plan("own")
    assert (plan.method, plan.removed, plan.budget) == ("own", ("c", "a", "b"), 3)
