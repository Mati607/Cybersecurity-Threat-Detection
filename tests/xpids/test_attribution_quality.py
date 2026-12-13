"""Tests for judging unit rankings against planted corruption."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("numpy")

from xpids.attribution.quality import (  # noqa: E402
    random_scores,
    ranking_quality,
    units_from_process_scores,
)
from xpids.attribution.units import TrainingUnit, UnitKind  # noqa: E402

ORDER = ["a", "b", "c", "d"]


def test_perfect_ranking():
    quality = ranking_quality({"a": 0.9, "b": 0.1, "c": 0.8, "d": 0.0}, {"a", "c"}, ORDER)
    assert (quality.roc_auc, quality.average_precision, quality.precision_at_k) == (1.0, 1.0, 1.0)
    assert quality.prevalence == 0.5 and quality.best_positive_rank == 1 and quality.positives == 2


def test_ranking_by_hand():
    # Ranked d, a, b, c; positives a and c land at ranks 2 and 4.
    quality = ranking_quality({"a": 0.5, "b": 0.3, "c": 0.1, "d": 0.9}, {"a", "c"}, ORDER)
    # AP = (1/2 * 1/2) + (1/2 * 2/4) = 0.5. Of the four positive-negative pairs
    # (a,b), (a,d), (c,b), (c,d), only a > b is ordered correctly: ROC AUC 1/4.
    assert quality.average_precision == pytest.approx(0.5)
    assert quality.roc_auc == pytest.approx(0.25)
    assert quality.precision_at_k == 0.5
    assert quality.best_positive_rank == 2


def test_ties_are_broken_by_unit_order_for_rank_metrics():
    quality = ranking_quality(dict.fromkeys(ORDER, 0.0), {"c"}, ORDER)
    assert quality.best_positive_rank == 3 and quality.precision_at_k == 0.0
    assert quality.roc_auc == 0.5 and quality.average_precision == pytest.approx(0.25)


def test_no_positives_gives_nan():
    quality = ranking_quality(dict.fromkeys(ORDER, 0.0), set(), ORDER)
    assert math.isnan(quality.roc_auc) and math.isnan(quality.average_precision)
    assert quality.best_positive_rank == 0


def test_scores_must_cover_the_order():
    with pytest.raises(ValueError):
        ranking_quality({"a": 1.0}, {"a"}, ORDER)


def test_units_take_the_largest_process_score():
    units = [
        TrainingUnit("u1", UnitKind.PROCESS_TREE, frozenset({"p1", "p2"})),
        TrainingUnit("u2", UnitKind.PROCESS_TREE, frozenset({"p3"})),
    ]
    scores = units_from_process_scores(units, {"p1": 0.2, "p2": 0.7})
    assert scores == {"u1": 0.7, "u2": -math.inf}


def test_random_scores_are_seeded():
    units = [TrainingUnit(u, UnitKind.PROCESS, frozenset({u})) for u in ORDER]
    assert random_scores(units, 1) == random_scores(units, 1)
    assert random_scores(units, 1) != random_scores(units, 2)
