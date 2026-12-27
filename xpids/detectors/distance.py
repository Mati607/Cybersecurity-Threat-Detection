"""How far a process lies from the training window's processes in FLASH's feature space.

FLASH's rule asks whether a node looks like its own type rather than another
type. :class:`NeighbourDistanceDetector` keeps the same node features (the
positionally encoded mean of token embeddings) and changes only the question:
is there any training process that looks like this one? Comparing the two
separates the node-type objective from the features it is applied to.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from xpids.detectors.base import NodeDetector, check_labels
from xpids.embeddings import SkipGramModel, node_features
from xpids.graph import ProvenanceGraph


class NeighbourDistanceDetector(NodeDetector):
    """Score = mean Euclidean distance to the ``neighbours`` nearest training processes.

    Features are standardised with the mean and standard deviation of the
    training processes; a constant feature is only centred. Processes that
    appear in the training graph solely as the object of a fork are not used
    as references: their features describe the fork, not the process. Files
    and flows score 0.

    Not responsible for: fitting the embedding (pass a fitted
    :class:`~xpids.embeddings.SkipGramModel`), messages between nodes, or
    node labels, which it ignores.
    """

    name = "neighbour_distance"

    def __init__(self, embedding: SkipGramModel, neighbours: int = 5) -> None:
        if neighbours < 1:
            raise ValueError("neighbours must be positive")
        self.embedding = embedding
        self.neighbours = neighbours
        self.mean = np.zeros(0)
        self.scale = np.ones(0)
        self.references = np.zeros((0, 0))

    def features(self, graph: ProvenanceGraph) -> np.ndarray:
        """FLASH's node features of ``graph``, in node order."""
        return node_features(list(graph.node_tokens().values()), self.embedding)

    def fit(self, graph: ProvenanceGraph, labels: Sequence[int]) -> "NeighbourDistanceDetector":
        check_labels(graph, labels)
        actors = {e.actor_id for e in graph.events}
        rows = [i for i, u in enumerate(graph.node_order()) if u in actors]
        if len(rows) < self.neighbours:
            raise ValueError(f"{len(rows)} acting training processes for {self.neighbours} neighbours")
        features = self.features(graph)[rows]
        deviation = features.std(axis=0)
        self.mean = features.mean(axis=0)
        self.scale = np.where(deviation > 0, deviation, 1.0)
        self.references = (features - self.mean) / self.scale
        return self

    def score(self, graph: ProvenanceGraph) -> List[float]:
        order = graph.node_order()
        scores = np.zeros(len(order))
        rows = [i for i, u in enumerate(order) if graph.nodes[u].is_process()]
        if rows:
            queries = (self.features(graph)[rows] - self.mean) / self.scale
            distances = np.linalg.norm(queries[:, None, :] - self.references[None, :, :], axis=2)
            scores[rows] = np.sort(distances, axis=1)[:, : self.neighbours].mean(axis=1)
        return scores.tolist()
