"""Tests for plausibility, fidelity, overlap and coverage measures."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from tests.xpids.explain_fixtures import SMALL, fitted, fork_chain  # noqa: E402
from xpids.explain.local_model import LocalEventModel  # noqa: E402
from xpids.explain.quality import (  # noqa: E402
    MessageCoverage,
    StepRecovery,
    fidelity,
    jaccard,
    mean_pairwise_jaccard,
    set_precision_recall,
    top_events,
)
from xpids.explain.scope import EventScope  # noqa: E402


def test_top_events_by_score():
    rng = np.random.default_rng(0)
    assert top_events([0.1, 0.9, 0.5], 2, rng) == {1, 2}
    assert top_events([0.1, 0.9], 5, rng) == {0, 1}
    assert top_events([0.1], 0, rng) == frozenset()
    with pytest.raises(ValueError):
        top_events([0.1], -1, rng)


def test_top_events_break_ties_at_random():
    rng = np.random.default_rng(0)
    chosen = [next(iter(top_events([0.0, 0.0, 0.0, -1.0], 1, rng))) for _ in range(300)]
    assert set(chosen) == {0, 1, 2}


def test_step_recovery_by_hand():
    result = StepRecovery.of([4.0, 3.0, 2.0, 1.0], [True, False, True, False])
    assert result.average_precision == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert result.roc_auc == pytest.approx(3 / 4)
    assert result.prevalence == 0.5


@pytest.mark.parametrize("steps, prevalence", [([True, True], 1.0), ([False, False], 0.0)])
def test_step_recovery_is_undefined_with_one_class(steps, prevalence):
    result = StepRecovery.of([1.0, 2.0], steps)
    assert math.isnan(result.average_precision) and math.isnan(result.roc_auc)
    assert result.prevalence == prevalence


def test_fidelity_matches_explicit_removal():
    graph = fork_chain()
    model = LocalEventModel(fitted(SMALL, graph), graph, "c")
    result = fidelity(model, [6, 5, 4, 3, 2, 1], [2, 6], np.random.default_rng(0))
    full, without, only, empty = model.scores_without_masking([range(6), [2, 3, 4, 5], [0, 1], []])
    assert result[2].necessity == pytest.approx(full - without, abs=1e-12)
    assert result[2].sufficiency_gap == pytest.approx(full - only, abs=1e-12)
    assert result[6].necessity == pytest.approx(full - empty, abs=1e-12)
    assert result[6].sufficiency_gap == pytest.approx(0.0, abs=1e-12)


def test_overlaps():
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 1.0
    assert mean_pairwise_jaccard([{1}, {1}, {2}]) == pytest.approx(1 / 3)
    assert math.isnan(mean_pairwise_jaccard([{1}]))


def test_message_coverage_counts_only_the_targets_own_steps():
    graph = fork_chain()
    scope = EventScope.of(graph, "c")
    coverage = MessageCoverage.of(graph, scope, {0, 2, 4, 5})
    assert coverage == MessageCoverage(own_steps=3, as_messages=1)
    symmetric = EventScope.of(graph, "c", symmetric=True)
    assert MessageCoverage.of(graph, symmetric, {0, 2, 4, 5}) == MessageCoverage(3, 3)


def test_set_precision_recall():
    assert set_precision_recall({1, 2}, {2, 3, 4}) == (0.5, pytest.approx(1 / 3))
    precision, recall = set_precision_recall(set(), {1})
    assert math.isnan(precision) and recall == 0.0
