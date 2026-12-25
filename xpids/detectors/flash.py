"""FLASH-style graph detector: token embeddings plus a GraphSAGE node-type classifier.

Follows the training and evaluation cells of
``system/Training_data_attribution_methods/E3_Cadets_attri.ipynb`` and
``system/Training_data_attribution_methods/Kellect_Flash.ipynb``: a
Word2Vec model is trained on the training nodes' token lists, each node's
feature is the mean of its positionally encoded token vectors, and a
two-layer GraphSAGE classifier learns to predict node types on the training
graph. At test time the notebooks flag a node when the predicted type
differs from its true type (``flag = (pred == graph.y)`` and
``~flag``). This detector exposes that rule as :meth:`FlashDetector.disagrees`
and, for ranking and threshold calibration, scores each node by
``1 - P(true type)`` from the classifier's output.

Differences from the notebooks, chosen for determinism and the compute
budget of the synthetic experiments: the Word2Vec model is the numpy
skip-gram of :mod:`xpids.embeddings` trained for a few epochs instead of
gensim for 300, and the classifier is the numpy port of
:mod:`xpids.sage`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Sequence

import numpy as np

from xpids.detectors.base import NodeDetector, check_labels
from xpids.embeddings import SkipGramConfig, SkipGramModel, node_features
from xpids.graph import ProvenanceGraph
from xpids.sage import GraphSageClassifier, SageConfig


@dataclass(frozen=True)
class FlashConfig:
    """Embedding and classifier settings of :class:`FlashDetector`."""

    embedding: SkipGramConfig = field(default_factory=SkipGramConfig)
    classifier: SageConfig = field(default_factory=SageConfig)

    @classmethod
    def from_dict(cls, values: dict) -> "FlashConfig":
        """Build from ``{"embedding": {...}, "classifier": {...}}`` (for example a TOML table)."""
        return cls(SkipGramConfig(**values.get("embedding", {})), SageConfig(**values.get("classifier", {})))


@dataclass(frozen=True)
class GraphTensors:
    """Node features and edge index of one provenance graph, in its node order."""

    features: np.ndarray
    sources: List[int]
    targets: List[int]


class FlashDetector(NodeDetector):
    """Type-disagreement detector with learned token embeddings and graph context.

    Not responsible for: choosing a threshold (see :mod:`xpids.evaluation`)
    or attribution.
    """

    name = "flash"

    def __init__(self, config: FlashConfig = FlashConfig(), name: str = "flash", checkpoint_every: int = 0) -> None:
        self.config = config
        self.name = name
        self.embedding = SkipGramModel(config.embedding)
        self.classifier = GraphSageClassifier(config.classifier, checkpoint_every)

    def tensors(self, graph: ProvenanceGraph) -> GraphTensors:
        """Features from the fitted embedding, and the edge index, of ``graph``."""
        sources, targets = graph.edge_index()
        features = node_features(list(graph.node_tokens().values()), self.embedding)
        return GraphTensors(features, sources, targets)

    def fit(self, graph: ProvenanceGraph, labels: Sequence[int]) -> "FlashDetector":
        check_labels(graph, labels)
        self.embedding.fit(list(graph.node_tokens().values()))
        data = self.tensors(graph)
        self.classifier.fit(data.features, data.sources, data.targets, labels)
        return self

    def type_probabilities(self, graph: ProvenanceGraph) -> np.ndarray:
        """Classifier output per node of ``graph``, shape ``(nodes, classes)``."""
        data = self.tensors(graph)
        if len(data.features) == 0:
            return np.zeros((0, self.config.classifier.classes))
        return self.classify(data)

    def classify(self, data: GraphTensors) -> np.ndarray:
        """Classifier output per row of ``data``, whose features and edges the caller may have changed."""
        return self.classifier.predict_proba(data.features, data.sources, data.targets)

    def score(self, graph: ProvenanceGraph) -> List[float]:
        probabilities = self.type_probabilities(graph)
        true_class = np.asarray(graph.class_labels(), dtype=int)
        return (1.0 - probabilities[np.arange(len(true_class)), true_class]).tolist()

    def rule_flags(self, graph: ProvenanceGraph) -> Optional[List[bool]]:
        return self.disagrees(graph)

    def disagrees(self, graph: ProvenanceGraph) -> List[bool]:
        """The notebooks' decision rule: predicted type differs from the true type."""
        predicted = self.type_probabilities(graph).argmax(axis=1)
        return [bool(p != t) for p, t in zip(predicted, graph.class_labels())]


class FrozenEmbeddingFlash(FlashDetector):
    """FLASH-style detector whose token embedding was fitted in advance; ``fit`` trains only the classifier.

    Used to separate a training unit's effect on the classifier from its
    effect on the embedding: leave-group-out refits of this detector keep the
    embedding of the full training window, which is the part of the model
    that classifier-gradient attribution such as TracIn can see.

    Not responsible for: fitting the embedding (pass a fitted
    :class:`~xpids.embeddings.SkipGramModel`).
    """

    def __init__(
        self, config: FlashConfig, embedding: SkipGramModel, name: str = "flash_frozen_embedding"
    ) -> None:
        super().__init__(config, name)
        self.embedding = embedding

    def fit(self, graph: ProvenanceGraph, labels: Sequence[int]) -> "FrozenEmbeddingFlash":
        check_labels(graph, labels)
        data = self.tensors(graph)
        self.classifier.fit(data.features, data.sources, data.targets, labels)
        return self


class DroppedMessages(Enum):
    """Which messages :class:`MessageAblatedFlash` withholds from the classifier."""

    NONE = "none"
    TO_PROCESSES = "to_processes"
    ALL = "all"


class MessageAblatedFlash(FrozenEmbeddingFlash):
    """Frozen-embedding detector trained and applied without some of the graph's messages.

    Node features are unchanged, so the forks' tokens remain; only the edges
    the classifier aggregates over are dropped. ``TO_PROCESSES`` removes the
    messages that forks deliver to the created process; ``ALL`` leaves a
    classifier of single nodes.
    """

    def __init__(self, config: FlashConfig, embedding: SkipGramModel, dropped: DroppedMessages) -> None:
        super().__init__(config, embedding, f"flash_without_messages_{dropped.value}")
        self.dropped = dropped

    def tensors(self, graph: ProvenanceGraph) -> GraphTensors:
        data = super().tensors(graph)
        if self.dropped is DroppedMessages.NONE:
            return data
        if self.dropped is DroppedMessages.ALL:
            return GraphTensors(data.features, [], [])
        kept = [i for i, e in enumerate(graph.events) if not graph.nodes[e.object_id].is_process()]
        return GraphTensors(data.features, [data.sources[i] for i in kept], [data.targets[i] for i in kept])


class ImputedParentFlash(FrozenEmbeddingFlash):
    """Frozen-embedding detector that gives every node without an incoming message an average parent.

    In the notebooks' directed graph the only such nodes are processes whose
    creation was not recorded. This detector adds one artificial sender whose
    features are the mean, over the training window's forks, of the forking
    process's features, and lets it send one message to each of them, in
    training and at test time. The sender has no label and is left out of the
    training loss.

    Not responsible for: recovering the actual parent.
    """

    def __init__(self, config: FlashConfig, embedding: SkipGramModel, name: str = "flash_imputed_parent") -> None:
        super().__init__(config, embedding, name)
        self.parent_features = np.zeros(0)

    def fit(self, graph: ProvenanceGraph, labels: Sequence[int]) -> "ImputedParentFlash":
        check_labels(graph, labels)
        data = self.tensors(graph)
        forks = [i for i, e in enumerate(graph.events) if graph.nodes[e.object_id].is_process()]
        if not forks:
            raise ValueError("the training window records no fork to take parents from")
        self.parent_features = data.features[[data.sources[i] for i in forks]].mean(axis=0)
        extended = self.with_parent(data)
        real = range(len(data.features))
        self.classifier.fit(extended.features, extended.sources, extended.targets, [*labels, 0], real)
        return self

    def with_parent(self, data: GraphTensors) -> GraphTensors:
        """``data`` with the artificial sender as its last row and its messages as the last edges."""
        count = len(data.features)
        orphans = sorted(set(range(count)) - set(data.targets))
        return GraphTensors(
            np.vstack([data.features, self.parent_features]),
            [*data.sources, *[count] * len(orphans)],
            [*data.targets, *orphans],
        )

    def classify(self, data: GraphTensors) -> np.ndarray:
        return super().classify(self.with_parent(data))[:-1]
