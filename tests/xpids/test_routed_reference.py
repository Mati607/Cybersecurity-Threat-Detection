"""Tests for scales fitted on part of the training scores, by hand on small tables."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import pytest

np = pytest.importorskip("numpy")

from xpids.detectors import (  # noqa: E402
    KEEP_ALL,
    CrossFitted,
    NodeDetector,
    ReferenceKind,
    ReferenceRule,
    RoutedDetector,
    ScaleScope,
    Stratum,
    TailModel,
)
from xpids.detectors.routed import RouteScale  # noqa: E402
from xpids.graph import (  # noqa: E402
    EventType,
    NodeType,
    ObjectProperties,
    ProvenanceEvent,
    ProvenanceGraph,
    ProvenanceNode,
)

OUTLIER = ReferenceRule(ReferenceKind.OUTLIER, 3.0)
HALF = ReferenceRule(ReferenceKind.TRIM, 0.5)


class TableDetector(NodeDetector):
    """Scores nodes from a table, 0 when absent."""

    def __init__(self, table: Dict[str, float]) -> None:
        self.table = table

    def fit(self, graph: ProvenanceGraph, labels: Sequence[int]) -> "TableDetector":
        return self

    def score(self, graph: ProvenanceGraph) -> List[float]:
        return [self.table.get(u, 0.0) for u in graph.node_order()]


def forest(roots: int, children: int) -> ProvenanceGraph:
    """Roots ``r0..`` that each read a file; ``r0`` also forks ``c0..``."""
    graph = ProvenanceGraph()
    graph.add_node(ProvenanceNode("f", NodeType.FILE, "/f"))
    for i in range(roots):
        graph.add_node(ProvenanceNode(f"r{i}", NodeType.PROCESS, "sh"))
        graph.add_event(ProvenanceEvent(f"r{i}", "f", EventType.READ, i, "sh", ObjectProperties(path="/f")))
    for i in range(children):
        graph.add_node(ProvenanceNode(f"c{i}", NodeType.PROCESS, "ls"))
        graph.add_event(ProvenanceEvent("r0", f"c{i}", EventType.FORK, roots + i, "sh", ObjectProperties()))
    return graph


def table(roots: Sequence[float], children: Sequence[float]) -> CrossFitted:
    """A component whose training and test scores are the given ones."""
    scores = {**{f"r{i}": s for i, s in enumerate(roots)}, **{f"c{i}": s for i, s in enumerate(children)}}
    return CrossFitted(TableDetector(scores), scores)


def test_a_route_scale_without_a_rule_uses_every_score():
    scale = RouteScale.fit({"x": [1.0, 2.0, 90.0]}, TailModel.EMPIRICAL)
    assert scale.kept == (True, True, True)
    assert scale.final.reference == (1.0, 2.0, 90.0)


def test_one_component_is_scaled_on_the_kept_scores():
    scale = RouteScale.fit({"x": [1.0, 90.0, 2.0, 80.0]}, TailModel.EMPIRICAL, HALF)
    assert scale.kept == (True, False, True, False)
    # Against {1, 2}, a score of 2 has p = 2/3 and one above both has p = 1/3.
    assert scale.surprisal({"x": 2.0}) == pytest.approx(-math.log(2 / 3))
    assert scale.surprisal({"x": 80.0}) == pytest.approx(math.log(3))


def test_the_rule_is_applied_again_to_the_sums():
    scale = RouteScale.fit({"x": [1.0, 2.0, 3.0, 4.0], "y": [4.0, 3.0, 9.0, 8.0]}, TailModel.EMPIRICAL, HALF)
    # Kept references: x {1, 2}, y {3, 4}. With p over 3, the summed surprisals of the four rows are
    # -log(3/3 * 2/3), -log(2/3 * 3/3), -log(1/3 * 1/3) twice, so the first two rows stay.
    assert (scale.parts["x"].reference, scale.parts["y"].reference) == ((1.0, 2.0), (3.0, 4.0))
    assert scale.kept == (True, True, False, False)
    assert scale.final.reference == pytest.approx((-math.log(2 / 3),) * 2)


def calibrated(rule: ReferenceRule, children: Sequence[float]) -> RoutedDetector:
    roots = [float(i) for i in range(6)]
    routes = {stratum: ["t"] for stratum in Stratum}
    graph = forest(len(roots), len(children))
    return RoutedDetector({}, routes, rule=rule).calibrate({"t": table(roots, children)}, graph)


def test_references_name_the_training_processes_behind_each_scale():
    children = [1.0, 2.0, 3.0, 4.0, 5.0, 300.0]
    assert calibrated(KEEP_ALL, children).references[Stratum.FORKED] == tuple(f"c{i}" for i in range(6))
    dropped = calibrated(OUTLIER, children)
    assert dropped.references[Stratum.FORKED] == tuple(f"c{i}" for i in range(5))
    assert dropped.references[Stratum.ROOT] == tuple(f"r{i}" for i in range(6))


def test_one_far_training_score_hides_others_unless_it_is_dropped():
    children = [1.0, 2.0, 3.0, 4.0, 5.0, 300.0]
    graph = forest(6, 6)
    flagged = {}
    for rule in (KEEP_ALL, OUTLIER):
        detector = calibrated(rule, children)
        detector.fitted["t"].detector.table["c0"] = 12.0
        flagged[rule.name] = detector.score_by_node(graph)["c0"] > -math.log(0.05)
    # All six: the tail starts at 5 with mean excess 295, so 12 adds only 7/295 to log(7/3).
    # Without 300: it starts at 4 with mean excess 1, so 12 adds 8 to log(6/3).
    assert flagged == {"all": False, "outlier@3": True}


def test_the_rule_does_nothing_on_scores_without_outliers():
    children = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    graph = forest(6, 6)
    assert calibrated(OUTLIER, children).score(graph) == calibrated(KEEP_ALL, children).score(graph)


def scoped(scope: ScaleScope, roots: Sequence[float], children: Sequence[float]) -> RoutedDetector:
    routes = {stratum: ["t"] for stratum in Stratum}
    detector = RoutedDetector({}, routes, TailModel.EMPIRICAL, scope=scope)
    return detector.calibrate({"t": table(roots, children)}, forest(len(roots), len(children)))


def test_window_scope_puts_both_strata_on_one_reference():
    roots, children = [1.0, 2.0, 3.0, 4.0], [5.0, 6.0]
    own = scoped(ScaleScope.STRATUM, roots, children).score_by_node(forest(4, 2))
    shared = scoped(ScaleScope.WINDOW, roots, children).score_by_node(forest(4, 2))
    # Among roots alone 4 is the highest of four, p = 2/5; among children 5 is the lowest of two, p = 1.
    assert (own["r3"], own["c0"]) == pytest.approx((-math.log(2 / 5), 0.0))
    # Among all six, 4 is exceeded by both children, p = 4/7, and 5 has p = 3/7.
    assert (shared["r3"], shared["c0"]) == pytest.approx((-math.log(4 / 7), -math.log(3 / 7)))


def test_window_scope_needs_no_forked_training_process():
    roots = [1.0, 2.0, 3.0]
    detector = scoped(ScaleScope.WINDOW, roots, [])
    assert detector.references[Stratum.FORKED] == detector.references[Stratum.ROOT] == ("r0", "r1", "r2")
    with pytest.raises(ValueError, match="no forked process"):
        scoped(ScaleScope.STRATUM, roots, [])


def test_window_scope_with_one_component_keeps_its_ranking():
    rng = np.random.default_rng(5)
    roots, children = rng.normal(size=30).tolist(), rng.normal(loc=1.0, size=10).tolist()
    by_node = scoped(ScaleScope.WINDOW, roots, children).score_by_node(forest(30, 10))
    raw = table(roots, children).training_scores
    ordered = sorted(raw, key=raw.__getitem__)
    assert all(by_node[a] <= by_node[b] for a, b in zip(ordered, ordered[1:]))
