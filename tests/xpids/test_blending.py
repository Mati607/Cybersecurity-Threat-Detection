"""Tests for the blend of detectors before and after a removal, on hand-made scores."""

from __future__ import annotations

from typing import Dict

import pytest

pytest.importorskip("numpy")

from tests.xpids.test_routed_detector import TableDetector  # noqa: E402
from xpids.blending import BlendedDetector, ThresholdReference, blend, scores_after_removal  # noqa: E402
from xpids.detectors import CrossFitted, RoutedDetector, ScaleScope, Stratum, TailModel  # noqa: E402
from xpids.graph import ProvenanceGraph  # noqa: E402
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402

PART = "table"
WINDOW = generate_benchmark(BenchmarkConfig(seed=0, train_sessions=8, test_sessions=4, test_attacks=1))
TRAIN = WINDOW.train
PROCESSES = [u for u in TRAIN.node_order() if TRAIN.nodes[u].is_process()]
ROOT = next(e.actor_id for e in TRAIN.events if e.actor_id not in {f.object_id for f in TRAIN.events})
REMOVED = frozenset([ROOT])


def calibrated(graph: ProvenanceGraph, table: Dict[str, float], training: Dict[str, float]) -> RoutedDetector:
    """A detector with one component whose window scores are ``training`` and whose other scores are ``table``."""
    routes = {stratum: [PART] for stratum in Stratum}
    detector = RoutedDetector({}, routes, TailModel.EMPIRICAL, scope=ScaleScope.WINDOW)
    return detector.calibrate({PART: CrossFitted(TableDetector(table), training)}, graph)


@pytest.fixture(scope="module")
def pair():
    """Detectors before and after ``ROOT`` is removed; ``ROOT`` looks ordinary before and unusual after."""
    ranks = {u: float(i) for i, u in enumerate(PROCESSES)}
    cleaned = TRAIN.without_actors(REMOVED)
    before = calibrated(TRAIN, ranks, {**ranks, ROOT: -1.0})
    kept = [u for u in cleaned.node_order() if cleaned.nodes[u].is_process()]
    after = calibrated(cleaned, {**ranks, ROOT: 1000.0}, {u: ranks[u] for u in kept})
    return before, after


def test_blend_is_a_weighted_mean():
    assert blend({"a": 1.0, "b": 4.0}, {"a": 3.0, "b": 0.0}, 0.25) == {"a": 1.5, "b": 3.0}


@pytest.mark.parametrize("weight", [-0.1, 1.1])
def test_weights_outside_the_unit_interval_are_rejected(weight):
    with pytest.raises(ValueError, match="weight"):
        blend({"a": 1.0}, {"a": 1.0}, weight)


def test_scores_of_different_nodes_are_not_blended():
    with pytest.raises(ValueError, match="different nodes"):
        blend({"a": 1.0}, {"b": 1.0}, 0.5)


def test_kept_processes_keep_cross_fitted_scores_and_removed_ones_are_scored_anew(pair):
    _, after = pair
    scores = scores_after_removal(after, TRAIN)
    assert set(scores) == set(PROCESSES)
    kept = after.training_surprisals()
    assert ROOT not in kept
    assert all(scores[u] == s for u, s in kept.items())
    assert scores[ROOT] == after.scales[Stratum.ROOT].surprisal({PART: 1000.0}) == max(scores.values())


@pytest.mark.parametrize("weight, position", [(0.0, 0), (1.0, 1)])
def test_extreme_weights_return_one_detector(pair, weight, position):
    blended = BlendedDetector(*pair, TRAIN, REMOVED, weight)
    assert blended.score_by_node(WINDOW.test) == pair[position].score_by_node(WINDOW.test)
    if weight == 0.0:
        assert blended.training_scores == pair[0].training_surprisals()


def test_half_weight_averages_both_detectors_on_new_and_training_processes(pair):
    before, after = pair
    blended = BlendedDetector(before, after, TRAIN, REMOVED, 0.5)
    first, second = before.score_by_node(TRAIN), after.score_by_node(TRAIN)
    assert blended.score_by_node(TRAIN) == pytest.approx({u: (first[u] + second[u]) / 2 for u in first})
    expected = (before.training_surprisals()[ROOT] + scores_after_removal(after, TRAIN)[ROOT]) / 2
    assert blended.training_scores[ROOT] == pytest.approx(expected)


def test_the_threshold_counts_removed_processes_only_when_asked_to(pair):
    blended = BlendedDetector(*pair, TRAIN, REMOVED, 1.0)
    highest_kept = max(s for u, s in blended.training_scores.items() if u != ROOT)
    assert blended.threshold(1.0) == blended.training_scores[ROOT] > highest_kept
    assert blended.threshold(1.0, ThresholdReference.KEPT) == highest_kept
