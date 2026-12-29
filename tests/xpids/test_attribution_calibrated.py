"""Tests for carrying component attributions through calibrated scales, by hand on a small graph."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.calibrated import calibrated_attribution  # noqa: E402
from xpids.attribution.loo import AttributionMatrix  # noqa: E402
from xpids.detectors import CrossFitted, NodeDetector, RoutedDetector, ScaleScope, Stratum, TailModel  # noqa: E402
from xpids.graph import (  # noqa: E402
    EventType,
    NodeType,
    ObjectProperties,
    ProvenanceEvent,
    ProvenanceGraph,
    ProvenanceNode,
)



class TableDetector(NodeDetector):
    """Scores nodes from a table, 0 when absent."""

    def __init__(self, table: Dict[str, float]) -> None:
        self.table = table

    def fit(self, graph: ProvenanceGraph, labels: Sequence[int]) -> "TableDetector":
        return self

    def score(self, graph: ProvenanceGraph) -> List[float]:
        return [self.table.get(u, 0.0) for u in graph.node_order()]


def tree(root: str, children: Sequence[str]) -> ProvenanceGraph:
    """``root`` forks every child."""
    graph = ProvenanceGraph()
    for name in (root, *children):
        graph.add_node(ProvenanceNode(name, NodeType.PROCESS, "sh"))
    for clock, child in enumerate(children):
        graph.add_event(ProvenanceEvent(root, child, EventType.FORK, clock, "sh", ObjectProperties()))
    return graph


def component(offset: float = 0.0, processes: str = "pqrs") -> CrossFitted:
    """Training scores ``offset``, ``offset + 1``, ... for ``processes``; the first is the root."""
    scores = {u: offset + i for i, u in enumerate(processes)}
    return CrossFitted(TableDetector(scores), scores)


def detector(root: Sequence[str], forked: Sequence[str], tail: TailModel = TailModel.EMPIRICAL) -> RoutedDetector:
    """Calibrated on four processes, or on five with an exponential tail, which then has one score above its start."""
    routes = {Stratum.ROOT: root, Stratum.FORKED: forked}
    processes = "pqrst" if tail is TailModel.EXPONENTIAL else "pqrs"
    fitted = {"x": component(0.0, processes), "y": component(10.0, processes)}
    return RoutedDetector({}, routes, tail, scope=ScaleScope.WINDOW).calibrate(fitted, tree("p", processes[1:]))


def matrix(baseline: Sequence[float], deltas: Sequence[Sequence[float]]) -> AttributionMatrix:
    units = tuple(f"u{i}" for i in range(len(deltas)))
    return AttributionMatrix(units, ("root", "kid"), np.array(baseline), np.array(deltas))


def test_one_component_moves_by_the_change_in_its_surprisal():
    # Against {0, 1, 2, 3}: p(0.5) = 4/5, p(1.5) = 3/5, p(3.5) = 1/5.
    parts = {"x": matrix([0.5, 1.5], [[1.0, 2.0], [0.0, -1.0]])}
    result = calibrated_attribution(detector(["x"], ["x"]), tree("root", ["kid"]), parts)
    assert result.baseline == pytest.approx([-math.log(4 / 5), -math.log(3 / 5)])
    assert result.deltas == pytest.approx(np.array([[math.log(4 / 3), math.log(3)], [0.0, -math.log(4 / 3)]]))


def test_a_change_that_crosses_no_training_score_counts_for_nothing_below_the_tail():
    result = calibrated_attribution(
        detector(["x"], ["x"]), tree("root", ["kid"]), {"x": matrix([0.2, 1.2], [[0.7, 0.7]])}
    )
    assert result.deltas.tolist() == [[0.0, 0.0]]


def test_the_exponential_tail_is_linear_in_the_change():
    # Training scores 0 to 4: the tail starts at 3 and its one excess is 1, so each unit of score adds 1.
    result = calibrated_attribution(
        detector(["x"], ["x"], TailModel.EXPONENTIAL),
        tree("root", ["kid"]),
        {"x": matrix([4.0, 5.0], [[1.0, 1.0], [2.5, -0.5]])},
    )
    assert result.deltas == pytest.approx(np.array([[1.0, 1.0], [2.5, -0.5]]))


def test_components_add_up_through_the_combined_scale():
    fitted = detector(["x", "y"], ["x", "y"], TailModel.EXPONENTIAL)
    parts = {"x": matrix([1.5, 2.5], [[0.6, 0.6]]), "y": matrix([11.5, 12.5], [[1.0, 0.0]])}
    result = calibrated_attribution(fitted, tree("root", ["kid"]), parts)
    scale = fitted.scales[Stratum.ROOT]
    assert result.deltas[0, 0] == pytest.approx(
        scale.surprisal({"x": 2.1, "y": 12.5}) - scale.surprisal({"x": 1.5, "y": 11.5})
    )
    assert result.deltas[0, 1] == pytest.approx(
        scale.surprisal({"x": 3.1, "y": 12.5}) - scale.surprisal({"x": 2.5, "y": 12.5})
    )


def test_a_target_uses_only_the_components_of_its_stratum():
    parts = {"x": matrix([0.5, 0.5], [[0.0, 0.0]]), "y": matrix([10.5, 10.5], [[3.0, 3.0]])}
    result = calibrated_attribution(detector(["x"], ["y"]), tree("root", ["kid"]), parts)
    assert result.deltas[0].tolist() == [0.0, pytest.approx(math.log(4))]


def test_missing_and_misaligned_components_are_rejected():
    both, graph = detector(["x", "y"], ["x", "y"]), tree("root", ["kid"])
    one = matrix([0.0, 0.0], [[0.0, 0.0]])
    with pytest.raises(KeyError, match="y"):
        calibrated_attribution(both, graph, {"x": one})
    with pytest.raises(ValueError, match="same units"):
        calibrated_attribution(both, graph, {"x": one, "y": matrix([0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]])})


def test_training_surprisals_rank_a_routed_detectors_own_window():
    values = detector(["x"], ["y"]).training_surprisals()
    # The window scope measures p (score 0) and q, r, s (scores 11, 12, 13) against four references each.
    assert values == pytest.approx(
        {"p": 0.0, "q": -math.log(4 / 5), "r": -math.log(3 / 5), "s": -math.log(2 / 5)}
    )


def test_training_surprisals_cover_processes_left_out_of_the_scales():
    fitted = {"x": component()}
    routes = {Stratum.ROOT: ["x"], Stratum.FORKED: ["x"]}
    routed = RoutedDetector({}, routes, TailModel.EMPIRICAL, scope=ScaleScope.WINDOW)
    values = routed.calibrate(fitted, tree("p", "qrs"), frozenset("s")).training_surprisals()
    # Without s the references are {0, 1, 2}, and its score of 3 is above them all.
    assert values["s"] == pytest.approx(math.log(4))
