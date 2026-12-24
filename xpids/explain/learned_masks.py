"""GNNExplainer's learned masks, over message edges as in the notebooks and over whole events.

The notebooks under ``system/Posthoc-explaination_methosd`` (``E3_PostHoc``,
``OpTC_PostHoc``, ``OpTC_Explainer``) explain each alert with PyTorch
Geometric's ``GNNExplainer(epochs=200)``, an ``attributes`` node mask and an
``object`` edge mask (Ying et al., 2019). :func:`gnn_explainer` follows that
implementation: masks are sigmoids of parameters drawn from small normal
distributions; Adam (learning rate 0.01) minimises the negative
log-probability of the *predicted* class plus size and entropy penalties with
the library's default coefficients; and the penalties cover only the entries
whose gradient was non-zero in the first step. The loss here is
``-log P(predicted type)``, whereas the value the notebooks obtain depends on
whether their network ends in a softmax.

The notebooks then count an edge as explained when its mask is above zero. A
sigmoid is always above zero, and the library sets to zero only the edges
without gradient, so that rule returns every message edge that can reach the
target, whatever the optimisation did.
:attr:`GnnExplanation.positive_messages` keeps this set, so that it can be
compared with a ranking by mask value.

:func:`event_mask_scores` uses the same optimiser and edge penalties with one
mask per event that covers both the event's tokens and its message, and
keeps the *anomaly score* high instead of the predicted class.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import FrozenSet, Tuple

import numpy as np

from xpids.explain.local_model import LocalEventModel, MaskMode
from xpids.sage import AdamState

EPS = 1e-15
FEATURE_INIT_STD = 0.1


@dataclass(frozen=True)
class MaskConfig:
    """Optimiser settings and penalties; the defaults are the notebooks' epochs and PyTorch Geometric's coefficients."""

    epochs: int = 200
    learning_rate: float = 0.01
    edge_size: float = 0.005
    edge_entropy: float = 1.0
    feature_size: float = 1.0
    feature_entropy: float = 0.1

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.learning_rate <= 0:
            raise ValueError("need at least one epoch and a positive learning rate")


@dataclass(frozen=True)
class GnnExplanation:
    """Edge-mask value per scope event (zero for events that carry no message to the target) and the feature mask."""

    message_scores: np.ndarray
    feature_mask: np.ndarray
    positive_messages: FrozenSet[int]


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function."""
    return 1.0 / (1.0 + np.exp(-x))


def penalty(mask: np.ndarray, active: np.ndarray, size: float, entropy: float, mean_size: bool
            ) -> Tuple[float, np.ndarray]:
    """Size and entropy penalty of the ``active`` entries of a sigmoid ``mask``, with its gradient in ``mask``.

    The size term is ``size`` times the sum (or the mean, with
    ``mean_size``) of the entries and the entropy term is ``entropy`` times
    their mean binary entropy.
    """
    gradient = np.zeros_like(mask)
    count = int(active.sum())
    if count == 0:
        return 0.0, gradient
    m = mask[active]
    size_weight = size / count if mean_size else size
    values = -m * np.log(m + EPS) - (1 - m) * np.log(1 - m + EPS)
    gradient[active] = size_weight + entropy / count * (np.log(1 - m + EPS) - np.log(m + EPS))
    return float(size_weight * m.sum() + entropy * values.mean()), gradient


def gnn_explainer(model: LocalEventModel, config: MaskConfig, rng: np.random.Generator, graph_nodes: int
                  ) -> GnnExplanation:
    """Learn a message-edge mask and a node-feature mask for the target's predicted type.

    ``graph_nodes`` is the size of the whole graph, which sets the standard
    deviation of the edge mask's initial values in the library.
    """
    full = model.full_mask()
    predicted = int(model.forward(full).probabilities[0].argmax())
    shape = (1, len(model.scope.nodes), model.token_sums.shape[2])
    params = {
        "edges": rng.normal(0.0, math.sqrt(2.0) * math.sqrt(1.0 / graph_nodes), (1, model.events)),
        "features": rng.normal(0.0, FEATURE_INIT_STD, shape),
    }
    adam = AdamState.zeros_like(params)
    active = {name: np.zeros(value.shape, dtype=bool) for name, value in params.items()}
    for epoch in range(config.epochs):
        edges, features = sigmoid(params["edges"]), sigmoid(params["features"])
        cache = model.forward(full, edges, features, MaskMode.ZERO_BASELINE)
        grads = model.backward(cache, _log_loss_gradient(cache.probabilities, predicted))
        edge_grad = grads.messages + penalty(edges, active["edges"], config.edge_size, config.edge_entropy, False)[1]
        feature_grad = grads.features + penalty(
            features, active["features"], config.feature_size, config.feature_entropy, True
        )[1]
        if epoch == 0:
            active = {"edges": grads.messages != 0.0, "features": grads.features != 0.0}
        adam.step(
            params,
            {"edges": edge_grad * edges * (1 - edges), "features": feature_grad * features * (1 - features)},
            config.learning_rate,
        )
    scores = np.where(active["edges"], sigmoid(params["edges"]), 0.0)[0]
    return GnnExplanation(scores, sigmoid(params["features"])[0], frozenset(np.flatnonzero(scores > 0).tolist()))


def _log_loss_gradient(probabilities: np.ndarray, target: int) -> np.ndarray:
    """Gradient of ``-log P(target)`` with respect to the output probabilities."""
    grad = np.zeros_like(probabilities)
    grad[:, target] = -1.0 / (probabilities[:, target] + EPS)
    return grad


def event_mask_scores(model: LocalEventModel, config: MaskConfig, rng: np.random.Generator) -> np.ndarray:
    """Learn one weight per event that keeps the target's anomaly score high with few events.

    Minimises ``-log(anomaly score)`` under the masked input plus the edge
    penalties of :class:`MaskConfig`. Weights use
    :attr:`~xpids.explain.local_model.MaskMode.DELETION`, so a weight of zero
    means that the event is absent.
    """
    params = {"events": rng.normal(0.0, FEATURE_INIT_STD, (1, model.events))}
    adam = AdamState.zeros_like(params)
    active = np.ones((1, model.events), dtype=bool)
    for _ in range(config.epochs):
        mask = sigmoid(params["events"])
        cache = model.forward(mask, mode=MaskMode.DELETION)
        fit = -model.anomaly_gradient(cache).events / (model.anomaly(cache)[:, None] + EPS)
        regular = penalty(mask, active, config.edge_size, config.edge_entropy, False)[1]
        adam.step(params, {"events": (fit + regular) * mask * (1 - mask)}, config.learning_rate)
    return sigmoid(params["events"])[0]
