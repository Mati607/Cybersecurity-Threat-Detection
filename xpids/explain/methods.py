"""Event-level explanations of a FLASH-style detection.

Every method returns one score per event of the target's
:class:`~xpids.explain.scope.EventScope`; a high score means that the event
raises the target's anomaly score ``1 - P(true type)``.

* :func:`occlusion_scores` removes one event at a time and rescores.
* :func:`shapley_scores` averages an event's marginal effect over random
  orders in which events are added, a Monte Carlo estimate of its Shapley
  value; its scores sum to the difference between the full and the empty
  scope for every number of orders.
* :func:`gradient_scores` is the first-order estimate of occlusion.
* :func:`integrated_gradient_scores` integrates the gradient along the
  straight path from all-zero features and messages to the actual input
  (Sundararajan, Taly and Yan, 2017).
* :func:`rarity_scores` never looks at the detector: an event scores the
  highest surprisal of any of its tokens among the training processes. It is
  the reference a model explanation has to exceed before it can be said to
  help find attack steps.

The learned masks (GNNExplainer and its event-level variant) are in
:mod:`xpids.explain.learned_masks`.

Not responsible for: judging the scores (see :mod:`xpids.explain.quality`).
"""

from __future__ import annotations

import numpy as np

from xpids.detectors.baselines import TokenRarityDetector
from xpids.explain.local_model import LocalEventModel, MaskMode
from xpids.graph import NodeType


def random_scores(model: LocalEventModel, rng: np.random.Generator) -> np.ndarray:
    """Uniform random scores."""
    return rng.random(model.events)


def occlusion_scores(model: LocalEventModel) -> np.ndarray:
    """Fall in the anomaly score when each event alone is removed (positions reassigned)."""
    everything = set(range(model.events))
    kept = [everything] + [everything - {e} for e in range(model.events)]
    scores = model.scores_without_masking(kept)
    return scores[0] - scores[1:]


def shapley_scores(model: LocalEventModel, orders: int, rng: np.random.Generator) -> np.ndarray:
    """Mean marginal effect of each event over ``orders`` random insertion orders."""
    if orders < 1:
        raise ValueError("need at least one order")
    total = np.zeros(model.events)
    for _ in range(orders):
        order = rng.permutation(model.events)
        scores = model.scores_without_masking([order[:size] for size in range(model.events + 1)])
        total[order] += np.diff(scores)
    return total / orders


def gradient_scores(model: LocalEventModel) -> np.ndarray:
    """Derivative of the anomaly score with respect to each event's weight at the actual input."""
    cache = model.forward(model.full_mask(), mode=MaskMode.DELETION)
    return model.anomaly_gradient(cache).events[0]


def integrated_gradient_scores(model: LocalEventModel, steps: int = 64) -> np.ndarray:
    """Integrated gradients over event weights from the zero baseline, by the midpoint rule."""
    if steps < 1:
        raise ValueError("need at least one step")
    path = (np.arange(steps) + 0.5) / steps
    cache = model.forward(np.repeat(path[:, None], model.events, axis=1), mode=MaskMode.ZERO_BASELINE)
    return model.anomaly_gradient(cache).events.mean(axis=0)


def rarity_scores(model: LocalEventModel, reference: TokenRarityDetector) -> np.ndarray:
    """Highest token surprisal of each event among the training processes ``reference`` was fitted on."""
    process = NodeType.PROCESS.class_index
    return np.array([
        max(reference.surprisal(token, process) for token in model.graph.events[index].tokens())
        for index in model.scope.events
    ])
