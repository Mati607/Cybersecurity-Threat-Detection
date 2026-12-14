"""TracIn gradient attribution for the FLASH-style detector's GraphSAGE classifier.

TracIn (Pruthi et al., 2020) estimates how much training on an example moved
a test quantity by replaying training: at each saved checkpoint it takes the
inner product of the example's loss gradient with the test quantity's
gradient, weights it by the learning rate, and sums over checkpoints. No
model is refitted, so it replaces the one refit per unit of exact
leave-group-out retraining (:mod:`xpids.attribution.loo`) with one gradient
per unit and checkpoint.

The sign convention matches :mod:`xpids.attribution.loo`. A gradient step
``theta <- theta - eta * g_u`` on unit ``u``'s share of the loss changes a
target's anomaly score ``s_t`` by about ``-eta * g_u . grad s_t``, so
removing ``u`` from training changes it by about ``+eta * g_u . grad s_t``.
The estimate of ``delta[u, t] = s_without_u(t) - s(t)`` is therefore

    ``sum_k w_k * g_u(theta_k) . P_k grad s_t(theta_k)``,

with ``w_k`` the learning rate times the number of epochs a checkpoint
stands for, and ``P_k`` either the identity (:attr:`TracInVariant.CHECKPOINTS`,
the original method's inner product) or Adam's per-parameter step scale
``1 / (sqrt(v_hat) + eps)`` at that checkpoint (:attr:`TracInVariant.ADAM`),
since the classifier is trained with Adam rather than plain gradient descent.
:attr:`TracInVariant.FINAL` uses only the last checkpoint.

What the estimate covers, and what it does not:

* a unit's loss terms are those of the training nodes that disappear with it
  (objects only its processes touched) plus its own processes, whose old
  training examples removal replaces; each term carries the weight
  ``1 / N`` it has in the full-window mean loss;
* gradients are taken in evaluation mode, without the dropout masks of the
  training steps and without weight decay, which is the same for every unit;
* it sees only the classifier: removing a unit also changes the token
  embedding and the neighbourhood averages of the nodes that remain, which
  it ignores. :class:`~xpids.detectors.flash.FrozenEmbeddingFlash` refits
  give the matching exact reference with the embedding held fixed.

Not responsible for: training the detector (fit a
:class:`~xpids.detectors.flash.FlashDetector` with ``checkpoint_every`` set)
or judging attributions (see :mod:`xpids.attribution.agreement` and
:mod:`xpids.attribution.quality`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Sequence

import numpy as np

from xpids.attribution.loo import AttributionMatrix
from xpids.attribution.units import TrainingUnit, remove_unit
from xpids.detectors.flash import FlashDetector
from xpids.graph import ProvenanceGraph
from xpids.sage import Checkpoint, GraphSageClassifier, GraphStructure, Params, softmax_backward


class TracInVariant(Enum):
    """Which checkpoints and which inner product a TracIn estimate uses."""

    CHECKPOINTS = "tracin_cp"
    ADAM = "tracin_adam"
    FINAL = "grad_dot_final"


@dataclass(frozen=True)
class GraphInputs:
    """Classifier inputs of one graph: features, message edges and node-type labels."""

    features: np.ndarray
    structure: GraphStructure
    labels: np.ndarray

    @classmethod
    def of(cls, detector: FlashDetector, graph: ProvenanceGraph, labels: Sequence[int]) -> "GraphInputs":
        """Inputs of ``graph`` under ``detector``'s fitted embedding."""
        data = detector.tensors(graph)
        structure = detector.classifier.structure(len(data.features), data.sources, data.targets)
        return cls(data.features, structure, np.asarray(labels, dtype=np.int64))


def flatten(params: Params) -> np.ndarray:
    """All parameters in one vector, in sorted name order."""
    return np.concatenate([params[name].ravel() for name in sorted(params)])


def unit_rows(graph: ProvenanceGraph, unit: TrainingUnit) -> np.ndarray:
    """Row indices of the nodes whose training examples ``unit``'s removal takes away.

    These are the nodes absent from the reduced graph, plus the unit's own
    processes, which can remain (another process forked them) but keep only
    their fork tokens.
    """
    kept = set(remove_unit(graph, unit).node_order())
    order = graph.node_order()
    return np.array([i for i, uuid in enumerate(order) if uuid not in kept or uuid in unit.processes], dtype=np.int64)


def unit_loss_gradients(classifier: GraphSageClassifier, train: GraphInputs, rows: Sequence[np.ndarray]) -> np.ndarray:
    """Gradient of each unit's share of the full-window mean loss, one flattened row per unit."""
    cache = classifier.forward(train.features, train.structure)
    total = len(train.labels)
    out = []
    for unit in rows:
        weights = np.zeros(total)
        weights[unit] = 1.0 / total
        _, grad_y2 = classifier.output_loss_gradient(cache.probabilities, train.labels, weights)
        out.append(flatten(classifier.backward(cache, train.structure, grad_y2)))
    return np.stack(out) if out else np.zeros((0, 0))


def score_gradients(classifier: GraphSageClassifier, test: GraphInputs, targets: Sequence[int]) -> np.ndarray:
    """Gradient of each target's anomaly score ``1 - P(true type)``, one flattened row per target."""
    cache = classifier.forward(test.features, test.structure)
    out = []
    for row in targets:
        grad_p = np.zeros_like(cache.probabilities)
        grad_p[row, test.labels[row]] = -1.0
        grad_y2 = softmax_backward(cache.probabilities, grad_p)
        out.append(flatten(classifier.backward(cache, test.structure, grad_y2)))
    return np.stack(out) if out else np.zeros((0, 0))


def checkpoint_weights(checkpoints: Sequence[Checkpoint]) -> List[float]:
    """Learning rate times the number of epochs since the previous checkpoint, per checkpoint."""
    weights, previous = [], 0
    for checkpoint in checkpoints:
        weights.append(checkpoint.learning_rate * (checkpoint.epoch - previous))
        previous = checkpoint.epoch
    return weights


def checkpoint_terms(
    classifier: GraphSageClassifier,
    checkpoint: Checkpoint,
    train: GraphInputs,
    test: GraphInputs,
    rows: Sequence[np.ndarray],
    targets: Sequence[int],
) -> Dict[TracInVariant, np.ndarray]:
    """Unweighted inner products at one checkpoint, ``(units, targets)``, plain and Adam-scaled."""
    replay = classifier.at(checkpoint.params)
    unit_grads = unit_loss_gradients(replay, train, rows)
    target_grads = score_gradients(replay, test, targets)
    scale = flatten(checkpoint.preconditioner())
    return {
        TracInVariant.CHECKPOINTS: unit_grads @ target_grads.T,
        TracInVariant.ADAM: unit_grads @ (target_grads * scale).T,
    }


def tracin(
    detector: FlashDetector,
    train: ProvenanceGraph,
    train_labels: Sequence[int],
    test: ProvenanceGraph,
    targets: Sequence[str],
    units: Sequence[TrainingUnit],
) -> Dict[TracInVariant, AttributionMatrix]:
    """TracIn estimates of every unit's leave-group-out delta for every target, per variant.

    ``detector`` must already be fitted on ``train`` with checkpoints
    recorded. Each matrix's ``baseline`` holds the fitted detector's target
    scores and ``refit_seconds`` the time per unit, the whole computation
    shared evenly across units.
    """
    checkpoints = detector.classifier.checkpoints
    if not checkpoints:
        raise ValueError("detector was fitted without checkpoints; set checkpoint_every")
    started = time.perf_counter()
    train_inputs = GraphInputs.of(detector, train, train_labels)
    test_inputs = GraphInputs.of(detector, test, test.class_labels())
    index = test.node_index()
    target_rows = [index[uuid] for uuid in targets]
    rows = [unit_rows(train, unit) for unit in units]
    totals = {v: np.zeros((len(units), len(targets))) for v in TracInVariant}
    for weight, checkpoint in zip(checkpoint_weights(checkpoints), checkpoints):
        terms = checkpoint_terms(detector.classifier, checkpoint, train_inputs, test_inputs, rows, target_rows)
        for variant in (TracInVariant.CHECKPOINTS, TracInVariant.ADAM):
            totals[variant] += weight * terms[variant]
        if checkpoint is checkpoints[-1]:
            totals[TracInVariant.FINAL] = checkpoint.learning_rate * terms[TracInVariant.CHECKPOINTS]
    per_unit = (time.perf_counter() - started) / max(len(units), 1)
    scores = detector.score_by_node(test)
    baseline = np.array([scores[uuid] for uuid in targets], dtype=float)
    ids = tuple(unit.unit_id for unit in units)
    return {
        variant: AttributionMatrix(ids, tuple(targets), baseline, deltas, (per_unit,) * len(units))
        for variant, deltas in totals.items()
    }
