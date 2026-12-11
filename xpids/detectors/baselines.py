"""Baseline detectors that use node tokens only.

The three baselines bracket what a provenance detector can get from token
statistics without graph learning:

* :class:`VocabularyDetector` flags tokens never seen in training, the
  shortcut that the M1 benchmark characterisation found to separate most
  attacks on the tagged benchmark;
* :class:`TokenRarityDetector` scores how rare a node's tokens are among
  training nodes of the same type, so rare-but-seen tokens also count;
* :class:`NaiveBayesTypeDetector` applies FLASH's decision rule (a node is
  anomalous when a classifier trained to predict node types from features
  disagrees with the node's true type) with a multinomial naive Bayes
  classifier over token counts in place of Word2Vec embeddings and
  GraphSAGE. The rule follows the evaluation cells of
  ``system/Training_data_attribution_methods/E3_Cadets_attri.ipynb``.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from xpids.detectors.base import NodeDetector, check_labels
from xpids.graph import NodeType, ProvenanceGraph

NUM_CLASSES = len(NodeType)


class VocabularyDetector(NodeDetector):
    """Score = fraction of a node's distinct tokens that never occur in training.

    Not responsible for: token frequencies or node types.
    """

    name = "vocabulary"

    def __init__(self) -> None:
        self.vocabulary: Set[str] = set()

    def fit(self, graph: ProvenanceGraph, labels: Sequence[int]) -> "VocabularyDetector":
        check_labels(graph, labels)
        self.vocabulary = {token for tokens in graph.node_tokens().values() for token in tokens}
        return self

    def score(self, graph: ProvenanceGraph) -> List[float]:
        scores = []
        for tokens in graph.node_tokens().values():
            distinct = set(tokens)
            scores.append(len(distinct - self.vocabulary) / len(distinct) if distinct else 0.0)
        return scores


class TokenRarityDetector(NodeDetector):
    """Score = mean surprisal of a node's distinct tokens among training nodes of its type.

    The surprisal of token ``t`` for type ``c`` is
    ``-log((df_c(t) + alpha) / (n_c + 2 * alpha))``, where ``df_c(t)`` counts the
    training nodes of observed type ``c`` whose token list contains ``t`` and
    ``n_c`` counts training nodes of that type. Test nodes are compared with
    training nodes of their true type.

    Not responsible for: token order or graph structure.
    """

    name = "token_rarity"

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self.document_frequency: Dict[int, Counter] = {}
        self.type_counts: Dict[int, int] = {}

    def fit(self, graph: ProvenanceGraph, labels: Sequence[int]) -> "TokenRarityDetector":
        check_labels(graph, labels)
        self.document_frequency = {c: Counter() for c in range(NUM_CLASSES)}
        self.type_counts = {c: 0 for c in range(NUM_CLASSES)}
        for label, tokens in zip(labels, graph.node_tokens().values()):
            self.document_frequency[label].update(set(tokens))
            self.type_counts[label] += 1
        return self

    def surprisal(self, token: str, node_class: int) -> float:
        """Surprisal of ``token`` among training nodes of class ``node_class``."""
        seen = self.document_frequency[node_class][token]
        return -math.log((seen + self.alpha) / (self.type_counts[node_class] + 2 * self.alpha))

    def score(self, graph: ProvenanceGraph) -> List[float]:
        scores = []
        for uuid, tokens in graph.node_tokens().items():
            node_class = graph.nodes[uuid].node_type.class_index
            distinct = sorted(set(tokens))
            values = [self.surprisal(token, node_class) for token in distinct]
            scores.append(sum(values) / len(values) if values else 0.0)
        return scores


class NaiveBayesTypeDetector(NodeDetector):
    """FLASH's type-disagreement rule with a multinomial naive Bayes node-type classifier.

    The classifier models a node's token counts given its class with Laplace
    smoothing ``alpha`` and learns class priors from the observed training
    labels. The anomaly score of a node is ``1 - P(true type | tokens)``;
    tokens never seen in training are ignored, as an embedding lookup for an
    out-of-vocabulary word would contribute nothing.

    Not responsible for: graph structure (it is the non-graph ablation of the
    FLASH detector) or choosing a threshold.
    """

    name = "naive_bayes_type"

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self.index: Dict[str, int] = {}
        self.log_prior = np.zeros(NUM_CLASSES)
        self.log_likelihood = np.zeros((NUM_CLASSES, 0))

    def fit(self, graph: ProvenanceGraph, labels: Sequence[int]) -> "NaiveBayesTypeDetector":
        check_labels(graph, labels)
        token_lists = list(graph.node_tokens().values())
        self.index = {t: i for i, t in enumerate(sorted({t for ts in token_lists for t in ts}))}
        counts = np.zeros((NUM_CLASSES, len(self.index)))
        for label, tokens in zip(labels, token_lists):
            for token, count in Counter(tokens).items():
                counts[label, self.index[token]] += count
        class_sizes = np.bincount(np.asarray(labels, dtype=int), minlength=NUM_CLASSES)
        self.log_prior = np.log((class_sizes + self.alpha) / (class_sizes.sum() + NUM_CLASSES * self.alpha))
        smoothed = counts + self.alpha
        self.log_likelihood = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        return self

    def class_posteriors(self, graph: ProvenanceGraph) -> np.ndarray:
        """``P(class | tokens)`` per node, shape ``(nodes, classes)``."""
        token_lists = list(graph.node_tokens().values())
        features = np.zeros((len(token_lists), len(self.index)))
        for row, tokens in enumerate(token_lists):
            for token, count in Counter(tokens).items():
                column = self.index.get(token)
                if column is not None:
                    features[row, column] += count
        joint = features @ self.log_likelihood.T + self.log_prior
        joint -= joint.max(axis=1, keepdims=True)
        posterior = np.exp(joint)
        return posterior / posterior.sum(axis=1, keepdims=True)

    def score(self, graph: ProvenanceGraph) -> List[float]:
        posterior = self.class_posteriors(graph)
        true_class = np.asarray(graph.class_labels(), dtype=int)
        return (1.0 - posterior[np.arange(len(true_class)), true_class]).tolist()

    def rule_flags(self, graph: ProvenanceGraph) -> Optional[List[bool]]:
        """FLASH's rule with this classifier: the most probable type differs from the true type."""
        predicted = self.class_posteriors(graph).argmax(axis=1)
        return [bool(p != t) for p, t in zip(predicted, graph.class_labels())]
