"""The FLASH-style classifier's output for one node, as a function of which events are present.

:class:`LocalEventModel` evaluates a fitted
:class:`~xpids.detectors.flash.FlashDetector` on the few nodes that can reach
a target (see :class:`~xpids.explain.scope.EventScope`) and gives every event
of the scope a weight between 0 and 1, applied to both of the event's routes
into the classifier: its token vectors in the endpoints' features and its
message. Token and message weights can also be set separately, which is how
an explainer that masks only edges is expressed.

Two conventions fix what a weight below 1 means (:class:`MaskMode`):

* ``DELETION``: means are taken over the remaining weight, so a weight of 0
  has the effect of removing the event from the graph, except that later
  tokens keep their original positional encoding;
* ``ZERO_BASELINE``: means keep their original denominators, so weights scale
  contributions towards all-zero features and messages. This is how
  PyTorch Geometric applies edge masks, and it gives path methods a
  well-defined starting point: under ``DELETION`` a mask and any multiple of
  it are equivalent, so the classifier is constant along the straight path
  from no events to all events.

:meth:`LocalEventModel.scores_without_masking` evaluates true removal of
events, with positions reassigned, and agrees with rescoring the filtered
graph; the quality measures use it for every method alike.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Collection, List, Optional, Sequence, Tuple

import numpy as np

from xpids.detectors.flash import FlashDetector
from xpids.embeddings import positional_encoding
from xpids.explain.scope import EventScope
from xpids.graph import ProvenanceGraph
from xpids.sage import l2_normalize_backward, softmax, softmax_backward


class MaskMode(Enum):
    """How event weights enter the means over tokens and messages (see the module docstring)."""

    DELETION = "deletion"
    ZERO_BASELINE = "zero_baseline"


@dataclass
class LocalCache:
    """Intermediate values of one batched local forward pass; the first axis is the mask batch."""

    features: np.ndarray
    feature_mask: np.ndarray
    token_total: np.ndarray
    weights: np.ndarray
    degree: np.ndarray
    agg1: np.ndarray
    y1: np.ndarray
    norm1: np.ndarray
    h1: np.ndarray
    agg2: np.ndarray
    y2: np.ndarray
    norm2: np.ndarray
    probabilities: np.ndarray
    mode: MaskMode


@dataclass(frozen=True)
class MaskGradients:
    """Gradients of a scalar with respect to the token, message and feature masks of each batch row."""

    tokens: np.ndarray
    messages: np.ndarray
    features: np.ndarray

    @property
    def events(self) -> np.ndarray:
        """Gradient with respect to one weight per event that applies to both routes."""
        return self.tokens + self.messages


def _safe(denominator: np.ndarray) -> np.ndarray:
    """``denominator`` with zeros replaced by one, for means whose numerator is then zero too."""
    return np.where(denominator > 0, denominator, 1.0)


class LocalEventModel:
    """One target's classification as a differentiable function of event weights.

    Masks have one row per evaluated configuration and one column per event
    of ``scope.events``.

    Not responsible for: fitting the detector or ranking events (see
    :mod:`xpids.explain.methods`).
    """

    def __init__(self, detector: FlashDetector, graph: ProvenanceGraph, target: str) -> None:
        self.classifier = detector.classifier
        self.graph = graph
        self.scope = EventScope.of(graph, target, detector.config.classifier.symmetric)
        self.true_class = graph.nodes[target].node_type.class_index
        self._read_tokens(detector)
        self._read_messages()

    @property
    def events(self) -> int:
        """Number of events in the scope."""
        return len(self.scope.events)

    def _read_tokens(self, detector: FlashDetector) -> None:
        """Token vectors per node and event, and their positionally encoded sums."""
        model, dim = detector.embedding, detector.config.embedding.vector_size
        nodes = {uuid: row for row, uuid in enumerate(self.scope.nodes)}
        self.vectors: List[List[Tuple[int, np.ndarray]]] = [[] for _ in nodes]
        for column, index in enumerate(self.scope.events):
            event = self.graph.events[index]
            known = [model.vector(t) for t in event.tokens() if model.has(t)]
            if known:
                for endpoint in (event.actor_id, event.object_id):
                    if endpoint in nodes:
                        self.vectors[nodes[endpoint]].append((column, np.vstack(known)))
        longest = max((sum(len(v) for _, v in groups) for groups in self.vectors), default=0)
        self.encoding = positional_encoding(longest, dim)
        self.token_sums = np.zeros((len(nodes), self.events, dim))
        self.token_counts = np.zeros((len(nodes), self.events))
        for row, groups in enumerate(self.vectors):
            position = 0
            for column, vectors in groups:
                encoded = vectors + self.encoding[position : position + len(vectors)]
                self.token_sums[row, column] += encoded.sum(axis=0)
                self.token_counts[row, column] += len(vectors)
                position += len(vectors)

    def _read_messages(self) -> None:
        """``routes[t, s, e]``: number of messages event ``e`` carries from node ``s`` to receiver ``t``."""
        nodes = {uuid: row for row, uuid in enumerate(self.scope.nodes)}
        self.routes = np.zeros((len(nodes), len(nodes), self.events))
        for column, index in enumerate(self.scope.events):
            event = self.graph.events[index]
            pairs = [(event.object_id, event.actor_id)]
            if self.scope.symmetric:
                pairs.append((event.actor_id, event.object_id))
            for receiver, sender in pairs:
                if nodes.get(receiver, len(nodes)) < self.scope.receivers:
                    self.routes[nodes[receiver], nodes[sender], column] += 1.0

    # --------------------------------------------------------------- forward

    def forward(
        self,
        token_mask: np.ndarray,
        message_mask: Optional[np.ndarray] = None,
        feature_mask: Optional[np.ndarray] = None,
        mode: MaskMode = MaskMode.DELETION,
    ) -> LocalCache:
        """Classify the target under each row of the masks.

        ``message_mask`` defaults to ``token_mask``; ``feature_mask`` (shape
        ``(rows, nodes, features)``, default all ones) multiplies the node
        features after averaging.
        """
        messages = token_mask if message_mask is None else message_mask
        if mode is MaskMode.DELETION:
            total = token_mask @ self.token_counts.T
        else:
            total = np.broadcast_to(self.token_counts.sum(axis=1), (len(token_mask), len(self.token_counts)))
        total = _safe(total)
        features = np.einsum("me,ned->mnd", token_mask, self.token_sums) / total[:, :, None]
        if feature_mask is None:
            feature_mask = np.ones_like(features)
        weights = np.einsum("me,tse->mts", messages, self.routes)
        if mode is MaskMode.DELETION:
            degree = weights.sum(axis=2)
        else:
            degree = np.broadcast_to(self.routes.sum(axis=(1, 2)), weights.shape[:2])
        return self._propagate(features, feature_mask, total, weights, _safe(degree), mode)

    def _propagate(self, features: np.ndarray, feature_mask: np.ndarray, total: np.ndarray, weights: np.ndarray,
                   degree: np.ndarray, mode: MaskMode) -> LocalCache:
        """The two GraphSAGE layers on the local nodes; only the target's second-layer output is computed."""
        p, config = self.classifier.params, self.classifier.config
        x = features * feature_mask
        agg1 = weights @ x / degree[:, :, None]
        z1 = (agg1 @ p["W_l1"] + p["b_l1"] + x @ p["W_r1"]).reshape(-1, config.hidden)
        y1, norm1 = self.classifier.normalize_hidden(z1)
        h1 = config.activation.apply(y1).reshape(len(x), -1, config.hidden)
        agg2 = np.einsum("ms,msh->mh", weights[:, 0], h1) / degree[:, :1]
        y2, norm2 = self.classifier.normalize_output(agg2 @ p["W_l2"] + p["b_l2"] + h1[:, 0] @ p["W_r2"])
        return LocalCache(features, feature_mask, total, weights, degree, agg1, y1, norm1, h1, agg2, y2, norm2,
                          softmax(y2), mode)

    def anomaly(self, cache: LocalCache) -> np.ndarray:
        """The detector's score ``1 - P(true type)`` of the target for every row."""
        return 1.0 - cache.probabilities[:, self.true_class]

    def full_mask(self) -> np.ndarray:
        """The one-row mask that keeps every event."""
        return np.ones((1, self.events))

    # -------------------------------------------------------------- backward

    def backward(self, cache: LocalCache, grad: np.ndarray) -> MaskGradients:
        """Mask gradients given the gradient ``grad`` (rows by classes) at the output probabilities."""
        p, config = self.classifier.params, self.classifier.config
        rows, nodes = cache.features.shape[:2]
        dz2 = self.classifier.normalize_output_backward(
            cache.y2, cache.norm2, softmax_backward(cache.probabilities, grad)
        )
        dagg2 = dz2 @ p["W_l2"].T
        dh1 = np.einsum("ms,mh->msh", cache.weights[:, 0] / cache.degree[:, :1], dagg2)
        dh1[:, 0] += dz2 @ p["W_r2"].T
        dz1 = dh1.reshape(-1, config.hidden) * config.activation.derivative(cache.y1)
        if config.normalize_hidden:
            dz1 = l2_normalize_backward(cache.y1, cache.norm1, dz1)
        dz1 = dz1.reshape(rows, nodes, config.hidden)
        dagg1 = dz1 @ p["W_l1"].T
        dx = dz1 @ p["W_r1"].T + np.einsum("mts,mtd->msd", cache.weights / cache.degree[:, :, None], dagg1)
        dweights = self._weight_gradient(cache, dagg1, dagg2)
        return MaskGradients(
            tokens=self._token_gradient(cache, dx * cache.feature_mask),
            messages=np.einsum("mts,tse->me", dweights, self.routes),
            features=dx * cache.features,
        )

    @staticmethod
    def _weight_gradient(cache: LocalCache, dagg1: np.ndarray, dagg2: np.ndarray) -> np.ndarray:
        """Gradient with respect to the summed message weight of every receiver-sender pair."""
        x = cache.features * cache.feature_mask
        grad = np.einsum("mtd,msd->mts", dagg1, x)
        grad[:, 0] += np.einsum("mh,msh->ms", dagg2, cache.h1)
        if cache.mode is MaskMode.DELETION:
            grad -= np.sum(dagg1 * cache.agg1, axis=2, keepdims=True)
            grad[:, 0] -= np.sum(dagg2 * cache.agg2, axis=1, keepdims=True)
        return grad / cache.degree[:, :, None]

    def _token_gradient(self, cache: LocalCache, dfeatures: np.ndarray) -> np.ndarray:
        scaled = dfeatures / cache.token_total[:, :, None]
        grad = np.einsum("mnd,ned->me", scaled, self.token_sums)
        if cache.mode is MaskMode.DELETION:
            grad -= np.sum(scaled * cache.features, axis=2) @ self.token_counts
        return grad

    def anomaly_gradient(self, cache: LocalCache) -> MaskGradients:
        """Gradient of :meth:`anomaly` with respect to the masks."""
        grad = np.zeros_like(cache.probabilities)
        grad[:, self.true_class] = -1.0
        return self.backward(cache, grad)

    # --------------------------------------------------------- true deletion

    def scores_without_masking(self, kept: Sequence[Collection[int]]) -> np.ndarray:
        """The target's anomaly score after keeping only each given set of scope columns.

        Token positions are reassigned as they would be in the filtered
        graph, so for any set that leaves the target at least one event the
        value equals the detector's score on ``graph.filter_events`` with the
        other scope events removed. With no event left the target has zero
        features and no messages.
        """
        mask = np.zeros((len(kept), self.events))
        features = np.zeros((len(kept), len(self.scope.nodes), self.token_sums.shape[2]))
        for row, columns in enumerate(kept):
            mask[row, list(columns)] = 1.0
            for node, groups in enumerate(self.vectors):
                present = [vectors for column, vectors in groups if mask[row, column]]
                if present:
                    stacked = np.concatenate(present)
                    features[row, node] = (stacked + self.encoding[: len(stacked)]).mean(axis=0)
        weights = np.einsum("me,tse->mts", mask, self.routes)
        cache = self._propagate(features, np.ones_like(features), np.ones(features.shape[:2]), weights,
                                _safe(weights.sum(axis=2)), MaskMode.DELETION)
        return self.anomaly(cache)
