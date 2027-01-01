"""Tests for event evidence of the calibrated combination, against rescoring filtered graphs."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from tests.xpids.explain_fixtures import SMALL, fork_chain  # noqa: E402
from xpids.detectors import FlashDetector, RoutedDetector, ScaleScope, Stratum, TokenRarityDetector  # noqa: E402
from xpids.explain.combined import CombinationExplainer, EventEvidence, rarity_without  # noqa: E402
from xpids.explain.local_model import LocalEventModel  # noqa: E402

BOTH = ("rarity", "flash")


@pytest.fixture(scope="module")
def graph():
    return fork_chain()


@pytest.fixture(scope="module")
def detector(graph):
    factories = {"rarity": TokenRarityDetector, "flash": lambda: FlashDetector(SMALL)}
    routes = {Stratum.ROOT: BOTH, Stratum.FORKED: BOTH}
    routed = RoutedDetector(factories, routes, folds=2, scope=ScaleScope.WINDOW)
    return routed.fit(graph, graph.class_labels())


@pytest.fixture(scope="module")
def explainer(detector, graph):
    return CombinationExplainer(detector, graph)


def test_the_surprisal_is_the_detectors_score(explainer, detector, graph):
    scores = detector.score_by_node(graph)
    for target in "abcd":
        assert explainer.evidence(target).surprisal == pytest.approx(scores[target])


@pytest.mark.parametrize("column", range(3))
def test_component_scores_equal_those_of_the_filtered_graph(explainer, detector, graph, column):
    evidence = explainer.evidence("c")
    removed = graph.events[evidence.events[column]]
    filtered = graph.filter_events(lambda e: e is not removed)
    kept = [c for c in range(len(evidence.events)) if c != column]
    scores = explainer.component_scores("c", [kept])
    for name in BOTH:
        expected = detector.fitted[name].detector.score_by_node(filtered)["c"]
        assert scores[name][0] == pytest.approx(expected)


def test_effects_are_differences_of_the_scaled_component_scores(explainer, detector):
    evidence = explainer.evidence("c")
    everything = range(len(evidence.events))
    scores = explainer.component_scores("c", [everything, [c for c in everything if c != 1]])
    scale = detector.scales[Stratum.FORKED]
    full, without = ({n: float(scores[n][row]) for n in BOTH} for row in (0, 1))
    assert evidence.effects[1] == pytest.approx(scale.surprisal(full) - scale.surprisal(without))
    for name in BOTH:
        part = scale.parts[name]
        assert evidence.by_component[name][1] == pytest.approx(part.surprisal(full[name]) - part.surprisal(without[name]))
    assert explainer.necessity("c", [frozenset({1})])[0] == pytest.approx(evidence.effects[1])


def test_events_of_others_do_not_change_token_rarity(explainer, graph):
    evidence = explainer.evidence("c")
    own = [graph.events[i].actor_id == "c" or graph.events[i].object_id == "c" for i in evidence.events]
    assert list(evidence.own) == own
    assert not all(own)
    assert all(evidence.by_component["rarity"][c] == 0.0 for c, mine in enumerate(own) if not mine)


def test_rarity_of_kept_events_by_hand(detector, graph):
    reference = detector.fitted["rarity"].detector
    model = LocalEventModel(detector.fitted["flash"].detector, graph, "d")
    column = next(c for c, i in enumerate(model.scope.events) if i == 6)
    tokens = ["exec-d", "EVENT_READ", "/f"]
    expected = sum(reference.surprisal(t, 0) for t in tokens) / 3
    assert rarity_without(model, reference, [[column], []]).tolist() == [pytest.approx(expected), 0.0]


def test_ranking_prefers_strong_then_early_events_and_top_drops_the_rest():
    evidence = EventEvidence("p", 1.0, (4, 5, 6, 7), np.array([0.2, 0.5, 0.2, -0.1]), {}, (True, False, True, True))
    assert evidence.ranked() == [1, 0, 2, 3]
    assert evidence.top(4) == [1, 0, 2]
    assert evidence.top(4, own_only=True) == [0, 2]
    assert evidence.top(1, own_only=True) == [0]


def test_other_components_are_rejected(graph):
    routes = {Stratum.ROOT: ["rarity"], Stratum.FORKED: ["rarity"]}
    alone = RoutedDetector({"rarity": TokenRarityDetector}, routes, folds=2).fit(graph, graph.class_labels())
    with pytest.raises(ValueError, match="expected components"):
        CombinationExplainer(alone, graph)
