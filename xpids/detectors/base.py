"""Common interface of node-level anomaly detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence

from xpids.graph import ProvenanceGraph


class NodeDetector(ABC):
    """A detector that scores every node of a provenance graph.

    ``fit`` sees the training graph and one class label per node in
    :meth:`ProvenanceGraph.node_order` (the observed labels, which may contain
    label noise). ``score`` returns one score per node of ``graph`` in the same
    order; higher scores are more anomalous.

    Not responsible for: choosing a decision threshold or evaluating scores
    (see :mod:`xpids.evaluation`).
    """

    name: str = "detector"

    @abstractmethod
    def fit(self, graph: ProvenanceGraph, labels: Sequence[int]) -> "NodeDetector":
        """Learn from ``graph`` and its node labels; returns ``self``."""

    @abstractmethod
    def score(self, graph: ProvenanceGraph) -> List[float]:
        """Anomaly score per node of ``graph``, aligned with its node order."""

    def rule_flags(self, graph: ProvenanceGraph) -> Optional[List[bool]]:
        """Threshold-free decisions per node, for detectors that define one; ``None`` otherwise.

        Type-classifier detectors return FLASH's rule (predicted type differs
        from the true type), aligned with ``graph``'s node order.
        """
        return None

    def score_by_node(self, graph: ProvenanceGraph) -> Dict[str, float]:
        """:meth:`score` keyed by node UUID."""
        return dict(zip(graph.node_order(), self.score(graph)))


def check_labels(graph: ProvenanceGraph, labels: Sequence[int]) -> None:
    """Raise if ``labels`` is not aligned with ``graph``'s node order."""
    if len(labels) != len(graph.node_order()):
        raise ValueError(f"{len(labels)} labels for {len(graph.node_order())} nodes")
