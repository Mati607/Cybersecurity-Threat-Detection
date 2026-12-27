"""Tests for cross-fitting, neighbour distances, tail scales and the routed detector, by hand on small inputs."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import pytest

np = pytest.importorskip("numpy")

from tests.xpids.explain_fixtures import fork_chain  # noqa: E402
from xpids.detectors import (  # noqa: E402
    CrossFitted,
    NeighbourDistanceDetector,
    NodeDetector,
    RoutedDetector,
    Stratum,
    TailModel,
    TailScale,
    TokenRarityDetector,
    cross_fitted_scores,
    process_strata,
)
from xpids.graph import ProvenanceGraph  # noqa: E402


class TableDetector(NodeDetector):
    """Scores nodes from a table, 0 when absent, and remembers the actors it was fitted on."""

    def __init__(self, table: Dict[str, float]) -> None:
        self.table = table
        self.actors: set = set()

    def fit(self, graph: ProvenanceGraph, labels: Sequence[int]) -> "TableDetector":
        self.actors = {e.actor_id for e in graph.events}
        return self

    def score(self, graph: ProvenanceGraph) -> List[float]:
        return [self.table.get(u, 0.0) for u in graph.node_order()]


class SeenDetector(TableDetector):
    """Scores 1 for the actors it was fitted on and 0 otherwise."""

    def score(self, graph: ProvenanceGraph) -> List[float]:
        return [float(u in self.actors) for u in graph.node_order()]


class PlaneDetector(NeighbourDistanceDetector):
    """Neighbour distances in hand-given two-dimensional features."""

    POINTS = {"a": (0.0, 1.0), "b": (2.0, 1.0), "c": (4.0, 1.0), "d": (6.0, 1.0)}

    def features(self, graph: ProvenanceGraph) -> np.ndarray:
        return np.array([self.POINTS.get(u, (99.0, 99.0)) for u in graph.node_order()])


def test_strata_follow_recorded_forks_and_skip_files():
    assert process_strata(fork_chain()) == {
        "a": Stratum.ROOT, "b": Stratum.FORKED, "c": Stratum.FORKED, "d": Stratum.ROOT,
    }


def test_cross_fitting_never_scores_a_process_with_a_detector_that_saw_it():
    graph = fork_chain()
    scores = cross_fitted_scores(lambda: SeenDetector({}), graph, graph.class_labels(), folds=2, seed=0)
    assert scores == dict.fromkeys("abcd", 0.0)
    with pytest.raises(ValueError, match="two folds"):
        cross_fitted_scores(lambda: SeenDetector({}), graph, graph.class_labels(), folds=1, seed=0)
    with pytest.raises(ValueError, match="labels"):
        cross_fitted_scores(lambda: SeenDetector({}), graph, [0], folds=2, seed=0)


def test_neighbour_distance_by_hand():
    graph = fork_chain()
    scores = PlaneDetector(None, neighbours=2).fit(graph, graph.class_labels()).score_by_node(graph)
    # x is 0, 2, 4, 6 with standard deviation sqrt(5); y is constant and only centred.
    # Each process is its own nearest reference, so the mean of two distances is half the gap of 2.
    assert [scores[u] for u in "abcd"] == pytest.approx([1 / math.sqrt(5)] * 4)
    assert scores["f"] == scores["g"] == 0.0


def test_processes_seen_only_as_fork_objects_are_no_references():
    # Without c's own events, c remains in the graph as the object of b's fork.
    graph = fork_chain().without_actors(["c"])
    assert "c" in graph.node_order()
    detector = PlaneDetector(None, neighbours=1).fit(graph, graph.class_labels())
    assert len(detector.references) == 3
    # a, b and d lie at 0, 2 and 6 (population variance 56/9); c at 4 is 2 away from both b and d.
    assert detector.score_by_node(fork_chain())["c"] == pytest.approx(2 / math.sqrt(56 / 9))


def test_neighbour_distance_rejects_unusable_settings():
    graph = fork_chain()
    with pytest.raises(ValueError, match="positive"):
        NeighbourDistanceDetector(None, neighbours=0)
    with pytest.raises(ValueError, match="4 acting"):
        PlaneDetector(None, neighbours=5).fit(graph, graph.class_labels())


def test_empirical_scale_by_hand():
    scale = TailScale.fit([3.0, 1.0, 2.0, 2.0], TailModel.EMPIRICAL)
    expected = {0.0: 5 / 5, 1.0: 5 / 5, 1.5: 4 / 5, 2.0: 4 / 5, 3.0: 2 / 5, 9.0: 1 / 5}
    assert {s: math.exp(-scale.surprisal(s)) for s in expected} == pytest.approx(expected)


def test_exponential_tail_by_hand():
    # The upper 40% of 1..5 starts at 3; the excesses 1 and 2 have mean 1.5.
    scale = TailScale.fit([1.0, 2.0, 3.0, 4.0, 5.0], TailModel.EXPONENTIAL, tail_fraction=0.4)
    assert (scale.tail_start, scale.mean_excess) == (3.0, 1.5)
    at_start = -math.log(4 / 6)
    assert scale.surprisal(3.0) == pytest.approx(at_start)
    assert scale.surprisal(6.0) == pytest.approx(at_start + 2.0)
    assert scale.surprisal(2.0) == pytest.approx(-math.log(5 / 6))


def test_exponential_tail_without_excesses_falls_back_to_counts():
    scale = TailScale.fit([1.0, 1.0, 1.0], TailModel.EXPONENTIAL)
    assert scale.surprisal(1.0) == 0.0
    assert scale.surprisal(2.0) == scale.surprisal(50.0) == pytest.approx(math.log(4))


@pytest.mark.parametrize("model", TailModel)
def test_scales_never_reverse_an_order(model):
    rng = np.random.default_rng(0)
    for _ in range(20):
        scale = TailScale.fit(rng.exponential(size=rng.integers(1, 30)).round(1).tolist(), model)
        values = [scale.surprisal(s) for s in np.linspace(-1, 8, 200)]
        assert all(b >= a for a, b in zip(values, values[1:]))


def test_scale_rejects_unusable_input():
    with pytest.raises(ValueError, match="no reference"):
        TailScale.fit([], TailModel.EMPIRICAL)
    with pytest.raises(ValueError, match="tail_fraction"):
        TailScale.fit([1.0], TailModel.EXPONENTIAL, tail_fraction=1.0)


def routed(root: Sequence[str], forked: Sequence[str]) -> RoutedDetector:
    """Empirical-tail detector over two tables, calibrated on ``fork_chain`` with its own scores."""
    tables = {"one": {"a": 1.0, "b": 10.0, "c": 20.0, "d": 3.0}, "two": {"a": 5.0, "b": 9.0, "c": 7.0, "d": 6.0}}
    fitted = {n: CrossFitted(TableDetector(t), {u: t[u] for u in "abcd"}) for n, t in tables.items()}
    routes = {Stratum.ROOT: root, Stratum.FORKED: forked}
    return RoutedDetector({}, routes, TailModel.EMPIRICAL).calibrate(fitted, fork_chain())


def test_each_stratum_uses_its_own_component_and_reference():
    scores = routed(["one"], ["two"]).score_by_node(fork_chain())
    # Roots a, d: "one" gives 1 < 3. Forked b, c: "two" gives 9 > 7. The larger of two has p = 2/3.
    high = -math.log(2 / 3)
    assert [scores[u] for u in "abcd"] == pytest.approx([0.0, high, 0.0, high])
    assert scores["f"] == scores["g"] == 0.0


def test_components_of_one_route_are_added_and_rescaled():
    scores = routed(["one", "two"], ["one", "two"]).score_by_node(fork_chain())
    # d is highest in both tables: its sum 2 log(3/2) is the largest of two again, so p = 2/3.
    assert (scores["a"], scores["d"]) == pytest.approx((0.0, -math.log(2 / 3)))
    # b and c each win one table, so their sums tie and both have p = 1.
    assert scores["b"] == scores["c"] == 0.0


def test_fit_matches_separately_cross_fitted_components():
    graph = fork_chain()
    labels = graph.class_labels()
    routes = {stratum: ["rarity"] for stratum in Stratum}
    whole = RoutedDetector({"rarity": TokenRarityDetector}, routes, folds=2).fit(graph, labels)
    parts = {"rarity": CrossFitted.fit(TokenRarityDetector, graph, labels, folds=2)}
    assert whole.score(graph) == RoutedDetector({}, routes).calibrate(parts, graph).score(graph)


def test_routes_must_cover_both_strata_and_the_window_must_hold_both():
    with pytest.raises(ValueError, match="every stratum"):
        RoutedDetector({}, {Stratum.ROOT: ["x"]})
    with pytest.raises(ValueError, match="every stratum"):
        RoutedDetector({}, {Stratum.ROOT: ["x"], Stratum.FORKED: []})
    lone = fork_chain().filter_events(lambda e: e.actor_id == "d")
    routes = {stratum: ["t"] for stratum in Stratum}
    with pytest.raises(ValueError, match="no forked process"):
        RoutedDetector({}, routes).calibrate({"t": CrossFitted(TableDetector({}), {"d": 0.0})}, lone)
