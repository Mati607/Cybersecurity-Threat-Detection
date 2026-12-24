"""Tests for the detector trained without some messages."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from tests.xpids.explain_fixtures import SMALL, fork_chain  # noqa: E402
from xpids.detectors import DroppedMessages, FlashDetector, FrozenEmbeddingFlash, MessageAblatedFlash  # noqa: E402


@pytest.fixture(scope="module")
def embedding():
    return FlashDetector(SMALL).embedding.fit(list(fork_chain().node_tokens().values()))


@pytest.mark.parametrize("dropped, edges", [(DroppedMessages.NONE, 7), (DroppedMessages.TO_PROCESSES, 5),
                                            (DroppedMessages.ALL, 0)])
def test_dropped_edges_and_unchanged_features(embedding, dropped, edges):
    graph = fork_chain()
    whole = FrozenEmbeddingFlash(SMALL, embedding).tensors(graph)
    part = MessageAblatedFlash(SMALL, embedding, dropped).tensors(graph)
    assert np.array_equal(whole.features, part.features)
    assert len(part.sources) == len(part.targets) == edges
    if dropped is DroppedMessages.TO_PROCESSES:
        order = graph.node_order()
        assert {order[t] for t in part.targets} == {"f", "g"}


def test_nothing_dropped_is_the_frozen_detector(embedding):
    graph = fork_chain()
    labels = graph.class_labels()
    plain = FrozenEmbeddingFlash(SMALL, embedding).fit(graph, labels).score(graph)
    assert MessageAblatedFlash(SMALL, embedding, DroppedMessages.NONE).fit(graph, labels).score(graph) == plain


def test_without_messages_a_score_depends_on_the_nodes_tokens_only(embedding):
    graph = fork_chain()
    detector = MessageAblatedFlash(SMALL, embedding, DroppedMessages.ALL).fit(graph, graph.class_labels())
    lone = graph.filter_events(lambda e: e.actor_id == "d")
    assert detector.score_by_node(lone)["d"] == pytest.approx(detector.score_by_node(graph)["d"], abs=1e-12)
