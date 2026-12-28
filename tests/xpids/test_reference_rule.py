"""Tests for the label-free choice of calibration scores, by hand and on planted outliers."""

from __future__ import annotations

import math
import random

import pytest

from xpids.detectors.reference import KEEP_ALL, ReferenceKind, ReferenceRule
from xpids.robust import MAD_TO_STD

TEN = [float(v) for v in range(1, 11)]


def trim(fraction: float) -> ReferenceRule:
    return ReferenceRule(ReferenceKind.TRIM, fraction)


def outlier(cut: float) -> ReferenceRule:
    return ReferenceRule(ReferenceKind.OUTLIER, cut)


def test_keeping_all_keeps_infinite_scores_too():
    assert KEEP_ALL.keep([1.0, math.inf]) == [True, True]


@pytest.mark.parametrize("fraction, kept", [(0.1, 9), (0.05, 10), (0.25, 8), (0.3, 7), (0.99, 1)])
def test_trimming_drops_a_fraction_from_the_top(fraction, kept):
    assert trim(fraction).keep(TEN) == [v <= kept for v in TEN]


def test_trimming_follows_the_scores_and_not_their_positions():
    assert trim(0.5).keep([9.0, 1.0, 8.0, 2.0]) == [False, True, False, True]
    # The second and third lowest tie, so both stay although only two of four were asked for.
    assert trim(0.5).keep([1.0, 2.0, 2.0, 3.0]) == [True, True, True, False]


def test_outlier_limit_by_hand():
    # Median 3 and median deviation 1, so the limit at cut 2 is 3 + 2 * 1.4826.
    scores = [1.0, 2.0, 3.0, 4.0, 100.0]
    assert outlier(2.0).upper_limit(scores) == pytest.approx(3.0 + 2.0 * MAD_TO_STD)
    assert outlier(2.0).keep(scores) == [True, True, True, True, False]
    # A cut just under 1 / 1.4826 drops the 4 as well.
    assert outlier(0.67).keep(scores) == [True, True, True, False, False]


def test_low_scores_are_never_outliers():
    assert outlier(1.0).keep([-1000.0, 1.0, 2.0, 3.0, 4.0]) == [True, True, True, True, False]


def test_outlier_rule_keeps_everything_without_spread():
    assert outlier(3.0).keep([1.0, 1.0, 1.0, 50.0]) == [True] * 4


def test_outlier_rule_drops_a_far_minority_and_only_that():
    rng = random.Random(3)
    benign = [rng.uniform(0.0, 1.0) for _ in range(70)]
    # Uniform scores have a MAD near 0.25, so nothing lies beyond a cut of 3; a 30% minority at 50 does.
    assert all(outlier(3.0).keep(benign))
    assert outlier(3.0).keep(benign + [50.0] * 30) == [True] * 70 + [False] * 30


@pytest.mark.parametrize("rule", [KEEP_ALL, trim(0.2), outlier(1.5)], ids=lambda r: r.name)
def test_every_rule_keeps_a_lower_set(rule):
    rng = random.Random(4)
    for _ in range(50):
        scores = [round(rng.expovariate(1.0), 1) for _ in range(rng.randint(1, 40))]
        kept = [s for s, k in zip(scores, rule.keep(scores)) if k]
        dropped = [s for s, k in zip(scores, rule.keep(scores)) if not k]
        assert kept
        assert not dropped or max(kept) < min(dropped)


def test_names_and_tables_round_trip():
    assert [r.name for r in (KEEP_ALL, trim(0.1), outlier(3.0))] == ["all", "trim@0.1", "outlier@3"]
    assert ReferenceRule.from_table({"kind": "outlier", "amount": 3.0}) == outlier(3.0)
    assert ReferenceRule.from_table({"kind": "all"}) == KEEP_ALL


@pytest.mark.parametrize("kind, amount", [
    (ReferenceKind.ALL, 1.0), (ReferenceKind.TRIM, None), (ReferenceKind.TRIM, 1.0),
    (ReferenceKind.OUTLIER, None), (ReferenceKind.OUTLIER, 0.0),
])
def test_unusable_rules_are_rejected(kind, amount):
    with pytest.raises(ValueError):
        ReferenceRule(kind, amount)


def test_an_empty_sample_is_rejected():
    for rule in (KEEP_ALL, trim(0.1), outlier(3.0)):
        with pytest.raises(ValueError, match="no scores"):
            rule.keep([])
