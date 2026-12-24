"""Small hand-made graphs and fitted detectors shared by the explanation tests."""

from __future__ import annotations

from xpids.detectors import FlashConfig, FlashDetector
from xpids.embeddings import SkipGramConfig
from xpids.graph import EventType, NodeType, ObjectProperties, ProvenanceEvent, ProvenanceGraph, ProvenanceNode
from xpids.sage import SageConfig

SMALL = FlashConfig(SkipGramConfig(vector_size=8, epochs=1), SageConfig(hidden=8, epochs=20))
SMALL_SYMMETRIC = FlashConfig(SkipGramConfig(vector_size=8, epochs=1), SageConfig(hidden=8, epochs=20, symmetric=True))


def fork_chain() -> ProvenanceGraph:
    """``a`` forks ``b``, ``b`` forks ``c``, and each touches files.

    Event indices: 0 a-fork->b, 1 a-read->f, 2 b-fork->c, 3 b-write->g, 4 c-read->g, 5 c-read->f,
    6 d-read->f (``d`` is an unrelated process).
    """
    graph = ProvenanceGraph()
    for uuid in "abcd":
        graph.add_node(ProvenanceNode(uuid, NodeType.PROCESS, f"exec-{uuid}"))
    for uuid in "fg":
        graph.add_node(ProvenanceNode(uuid, NodeType.FILE, f"/{uuid}"))
    rows = [
        ("a", "b", EventType.FORK, "exec-b"),
        ("a", "f", EventType.READ, "/f"),
        ("b", "c", EventType.FORK, "exec-c"),
        ("b", "g", EventType.WRITE, "/g"),
        ("c", "g", EventType.READ, "/g"),
        ("c", "f", EventType.READ, "/f"),
        ("d", "f", EventType.READ, "/f"),
    ]
    for time, (actor, target, action, path) in enumerate(rows):
        graph.add_event(ProvenanceEvent(actor, target, action, time, f"exec-{actor}", ObjectProperties(path=path)))
    return graph


def fitted(config: FlashConfig, graph: ProvenanceGraph) -> FlashDetector:
    """A detector fitted on ``graph`` with its true node types."""
    return FlashDetector(config).fit(graph, graph.class_labels())
