"""Tests for the detector that imputes missing parents and for the message-shortcut measure."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from tests.xpids.explain_fixtures import SMALL, fork_chain  # noqa: E402
from xpids.detectors import FlashDetector, FrozenEmbeddingFlash, ImputedParentFlash  # noqa: E402
from xpids.detectors.flash import GraphTensors  # noqa: E402
from xpids.explain import MessageShortcut  # noqa: E402


@pytest.fixture(scope="module")
def embedding():
    return FlashDetector(SMALL).embedding.fit(list(fork_chain().node_tokens().values()))


@pytest.fixture(scope="module")
def imputed(embedding):
    graph = fork_chain()
    return ImputedParentFlash(SMALL, embedding).fit(graph, graph.class_labels())


def test_parent_is_the_mean_of_the_forking_processes(imputed):
    graph = fork_chain()
    index, rows = graph.node_index(), imputed.tensors(graph).features
    # a forks b and b forks c.
    assert np.allclose(imputed.parent_features, (rows[index["a"]] + rows[index["b"]]) / 2)


def test_only_roots_receive_the_artificial_message(imputed):
    graph = fork_chain()
    order, data = graph.node_order(), imputed.tensors(graph)
    extended = imputed.with_parent(data)
    assert len(extended.features) == len(order) + 1
    added = list(zip(extended.sources, extended.targets))[len(graph.events):]
    assert {source for source, _ in added} == {len(order)}
    assert [order[target] for _, target in added] == ["a", "d"]


def test_scores_exist_for_real_nodes_only_and_differ_from_the_plain_detector(imputed, embedding):
    graph = fork_chain()
    plain = FrozenEmbeddingFlash(SMALL, embedding).fit(graph, graph.class_labels())
    assert len(imputed.score(graph)) == len(graph.node_order())
    assert not np.allclose(imputed.score(graph), plain.score(graph))


def test_a_window_without_forks_is_rejected(embedding):
    lone = fork_chain().filter_events(lambda e: e.actor_id == "d")
    with pytest.raises(ValueError, match="no fork"):
        ImputedParentFlash(SMALL, embedding).fit(lone, lone.class_labels())


class StubDetector(FlashDetector):
    """Calls a node a process exactly when it receives no message, otherwise a file."""

    def classify(self, data: GraphTensors) -> np.ndarray:
        receives = np.isin(np.arange(len(data.features)), data.targets)
        return np.stack([~receives, receives, np.zeros_like(receives)], axis=1).astype(float)


def test_shortcut_by_hand(embedding):
    graph = fork_chain()
    stub = StubDetector(SMALL)
    stub.embedding = embedding
    result = MessageShortcut.of(stub, graph)
    assert (result.files_with, result.files_without) == (0.0, 1.0)
    assert math.isnan(result.flows_with) and math.isnan(result.flows_without)


def test_withholding_every_edge_equals_withholding_one_nodes_edges(embedding):
    graph = fork_chain()
    detector = FrozenEmbeddingFlash(SMALL, embedding).fit(graph, graph.class_labels())
    data, row = detector.tensors(graph), graph.node_index()["f"]
    kept = [(s, t) for s, t in zip(data.sources, data.targets) if t != row]
    alone = detector.classify(GraphTensors(data.features, [s for s, _ in kept], [t for _, t in kept]))
    none = detector.classify(GraphTensors(data.features, [], []))
    assert np.allclose(alone[row], none[row], atol=1e-14)
