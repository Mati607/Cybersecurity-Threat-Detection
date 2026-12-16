"""Exact re-optimisation of the classifier's final layer, and a stationary final layer.

The 2026-12-15 influence experiment found the FLASH-style classifier far
from a stationary point of its regularised objective (the final-layer loss
gradient about 40 times the weight-decay term) and its final-layer Hessian
indefinite. This module shows why and removes the confound.

**The final layer is scale invariant.** ``SAGEConv(normalize=True)``
divides ``z_i = Theta^T phi_i`` by its norm, and ``z_i`` is linear in
``Theta`` (the bias is one of its rows), so every node's loss satisfies
``l_i(c Theta) = l_i(Theta)`` for ``c > 0``. Two consequences follow, and
the tests check both: every loss gradient is orthogonal to ``Theta``
(``grad l . Theta = 0``), and the loss Hessian maps ``Theta`` to minus the
gradient (``H_loss Theta = -grad l``). The weight-decay objective
``l(Theta) + (weight_decay / 2) |Theta|^2`` therefore has no stationary point
other than ``Theta = 0``: its gradient ``grad l + weight_decay Theta`` is the
sum of two orthogonal vectors, so the stationarity gap of
:class:`~xpids.attribution.influence.HessianDiagnostics` is at least 1 for
every ``Theta != 0``, and the representer decomposition, which needs such a
point, cannot hold for this layer. Weight decay only shrinks ``|Theta|``,
which changes no prediction.

**Stationary final layer.** The remaining candidate is a stationary
direction of the unregularised loss. :func:`stationary_classifier` keeps the
trained first layer and token embedding and re-optimises only the final
layer with damped Newton steps, rescaling ``Theta`` back to its trained norm
after every step (:meth:`FinalLayerObjective.retract`). On the synthetic
benchmark this descent does not converge: it lowers the loss by driving
single nodes' outputs ``z_i`` towards zero, where ``z_i / |z_i|`` can be
turned to any class with an arbitrarily small change of ``Theta``, so the
loss has no interior minimum to converge to and its Hessian grows without
bound. :func:`output_norm_ratio` measures how close the outputs come to
that singularity.

With ``SageConfig(normalize_output=False, double_softmax=False)`` (an
ablation) the final layer is multinomial logistic regression on ``phi_i``
with weight decay, a strictly convex objective with one stationary point;
:func:`stationary_classifier` then minimises the regularised objective
itself, and Newton's method converges in a few steps.

**Exact reference.** :func:`final_layer_leave_group_out` re-optimises the
final layer with each unit's nodes taken out of the loss, starting from the
stationary parameters, and measures the change in every target's anomaly
score. The node features ``phi_i`` (first layer and neighbourhood
averages) are held at their full-window values, exactly as in the influence
estimates, so the gap between an estimate and this reference is the error
of the second-order approximation alone, and the gap between this reference
and full leave-group-out retraining is the effect of everything the final
layer does not see. The remaining nodes are weighted ``1/(N - |u|)``, as a
refit on the reduced window would weight them. (For the normalised layer,
whose re-optimised objective has no weight decay, this changes the
objective by a constant factor and not its minimiser.)

**Optimiser.** :func:`newton_minimise` uses the exact final-layer Hessian of
:mod:`xpids.attribution.influence`, shifts its spectrum when it is
indefinite, and backtracks until the Armijo condition holds. The loss is not
convex, so a warm-started re-optimisation finds the local minimum nearest
the full-window solution, which is the one leave-group-out retraining from
the same model is meant to measure.

Not responsible for: the estimates themselves (see
:mod:`xpids.attribution.influence`), or retraining the first layer and the
embedding (see :mod:`xpids.attribution.loo`).
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Protocol, Sequence, Tuple

import numpy as np

from xpids.attribution.influence import (
    LastLayerView,
    last_layer_parameters,
    output_hessians,
    output_loss_gradients,
    weighted_loss_hessian,
)
from xpids.attribution.loo import AttributionMatrix
from xpids.attribution.solvers import extreme_eigenvalues
from xpids.attribution.tracin import GraphInputs, unit_rows
from xpids.attribution.units import TrainingUnit
from xpids.detectors.flash import FlashDetector
from xpids.graph import ProvenanceGraph
from xpids.sage import GraphSageClassifier, softmax


@dataclass(frozen=True)
class NewtonConfig:
    """Stopping rule and line search of :func:`newton_minimise`.

    The optimiser stops when the gradient norm is at most
    ``gradient_tolerance``. ``min_curvature`` is the smallest eigenvalue the
    shifted Hessian is given when the Hessian is indefinite or singular.
    """

    max_iterations: int = 50
    gradient_tolerance: float = 1e-9
    armijo: float = 1e-4
    backtrack: float = 0.5
    max_backtracks: int = 40
    min_curvature: float = 1e-6

    def __post_init__(self) -> None:
        if self.max_iterations < 0 or self.gradient_tolerance <= 0 or self.min_curvature <= 0:
            raise ValueError("max_iterations must be non-negative, tolerances positive")
        if not 0 < self.armijo < 1 or not 0 < self.backtrack < 1:
            raise ValueError("armijo and backtrack must be in (0, 1)")


@dataclass(frozen=True)
class OptimisationTrace:
    """How :func:`newton_minimise` ended: iterations, final objective and gradient norm."""

    iterations: int
    objective: float
    gradient_norm: float
    converged: bool

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return asdict(self)


class Objective(Protocol):
    """A twice-differentiable function of a parameter vector, with a retraction onto its domain."""

    def value_and_gradient(self, theta: np.ndarray) -> Tuple[float, np.ndarray]:
        """Objective value and gradient at ``theta``."""
        ...

    def hessian(self, theta: np.ndarray) -> np.ndarray:
        """Symmetric Hessian at ``theta``."""
        ...

    def retract(self, theta: np.ndarray) -> np.ndarray:
        """A point with the same objective value that the optimiser continues from."""
        ...


def newton_direction(hessian: np.ndarray, gradient: np.ndarray, min_curvature: float) -> np.ndarray:
    """``-(H + shift I)^{-1} g`` with the smallest shift that gives every eigenvalue at least ``min_curvature``."""
    shift = max(0.0, min_curvature - extreme_eigenvalues(hessian)[0])
    return -np.linalg.solve(hessian + shift * np.eye(len(gradient)), gradient)


def newton_minimise(
    objective: Objective, theta: np.ndarray, config: NewtonConfig = NewtonConfig()
) -> Tuple[np.ndarray, OptimisationTrace]:
    """Damped Newton descent from ``theta`` with an Armijo backtracking line search."""
    theta = objective.retract(np.array(theta, dtype=float))
    value, gradient = objective.value_and_gradient(theta)
    for iteration in range(config.max_iterations + 1):
        norm = float(np.linalg.norm(gradient))
        if norm <= config.gradient_tolerance:
            return theta, OptimisationTrace(iteration, value, norm, True)
        if iteration == config.max_iterations:
            return theta, OptimisationTrace(iteration, value, norm, False)
        direction = newton_direction(objective.hessian(theta), gradient, config.min_curvature)
        step = line_search(objective, theta, value, gradient, direction, config)
        if step is None:
            return theta, OptimisationTrace(iteration, value, norm, False)
        theta = objective.retract(step)
        value, gradient = objective.value_and_gradient(theta)
    raise AssertionError("unreachable")


def line_search(
    objective: Objective,
    theta: np.ndarray,
    value: float,
    gradient: np.ndarray,
    direction: np.ndarray,
    config: NewtonConfig,
) -> np.ndarray | None:
    """First point ``theta + t d`` with ``t = backtrack^k`` meeting the Armijo condition, or ``None``."""
    slope = float(gradient @ direction)
    t = 1.0
    for _ in range(config.max_backtracks):
        candidate = theta + t * direction
        if objective.value_and_gradient(candidate)[0] <= value + config.armijo * t * slope:
            return candidate
        t *= config.backtrack
    return None


class FinalLayerObjective:
    """``sum_i w_i l_i(Theta^T phi_i) + (weight_decay / 2) |Theta|^2`` with fixed node features ``phi_i``.

    ``l_i`` is the classifier's own per-node loss (cross-entropy through L2
    normalisation and, by default, two softmaxes). With ``w_i = 1/N`` and the
    classifier's weight decay this is the objective
    :meth:`~xpids.sage.GraphSageClassifier.fit` descends, restricted to the
    final layer. With ``weight_decay = 0`` and ``norm`` set, the objective is
    scale invariant and :meth:`retract` rescales ``Theta`` to that norm.

    Not responsible for: choosing which nodes are removed (see :meth:`for_removal`).
    """

    def __init__(
        self,
        classifier: GraphSageClassifier,
        view: LastLayerView,
        weights: np.ndarray,
        weight_decay: float = 0.0,
        norm: float | None = None,
    ) -> None:
        if weight_decay < 0 or (norm is not None and (norm <= 0 or weight_decay > 0)):
            raise ValueError("norm needs a positive value and no weight decay")
        self.classifier = classifier
        self.features = view.features
        self.labels = view.labels
        self.weights = np.asarray(weights, dtype=float)
        self.classes = view.classes
        self.weight_decay = weight_decay
        self.norm = norm

    @classmethod
    def for_removal(
        cls, classifier: GraphSageClassifier, view: LastLayerView, removed: np.ndarray, theta: np.ndarray
    ) -> "FinalLayerObjective":
        """The final-layer objective over the nodes not in ``removed``, re-weighted to a mean.

        For an L2-normalised output the objective is the unregularised loss
        on the sphere ``|Theta| = |theta|``; otherwise it carries the
        classifier's weight decay.
        """
        weights = np.ones(len(view.labels))
        weights[np.asarray(removed, dtype=np.int64)] = 0.0
        weights /= max(weights.sum(), 1.0)
        if classifier.config.normalize_output:
            return cls(classifier, view, weights, 0.0, float(np.linalg.norm(theta)))
        return cls(classifier, view, weights, classifier.config.weight_decay)

    def outputs(self, theta: np.ndarray) -> np.ndarray:
        """Pre-normalisation outputs ``z_i = Theta^T phi_i`` of every node."""
        return self.features @ theta.reshape(self.features.shape[1], self.classes)

    def value_and_gradient(self, theta: np.ndarray) -> Tuple[float, np.ndarray]:
        """Objective value and its gradient in flattened ``Theta``."""
        z = self.outputs(theta)
        y, _ = self.classifier.normalize_output(z)
        loss, _ = self.classifier.output_loss_gradient(softmax(y), self.labels, self.weights)
        grad_z = output_loss_gradients(self.classifier, z, self.labels) * self.weights[:, None]
        gradient = (self.features.T @ grad_z).ravel() + self.weight_decay * theta
        return loss + 0.5 * self.weight_decay * float(theta @ theta), gradient

    def hessian(self, theta: np.ndarray) -> np.ndarray:
        """Hessian in flattened ``Theta``: weighted node Hessians plus ``weight_decay I``."""
        node_hessians = output_hessians(self.classifier, self.outputs(theta), self.labels)
        loss = weighted_loss_hessian(self.features, node_hessians, self.weights)
        return loss + self.weight_decay * np.eye(len(theta))

    def retract(self, theta: np.ndarray) -> np.ndarray:
        """``theta`` rescaled to ``norm`` (unchanged when no norm is set)."""
        if self.norm is None:
            return theta
        return theta * (self.norm / max(float(np.linalg.norm(theta)), 1e-300))


@dataclass(frozen=True)
class ScaleDiagnostics:
    """Scale-invariance quantities of a final layer on the full training window.

    ``cosine`` is the cosine between the loss gradient and ``Theta`` (zero for
    a scale-invariant loss). ``scaled_gradient`` is ``|grad l| |Theta|``,
    which does not change when ``Theta`` is rescaled and is zero exactly at a
    stationary direction. ``stationarity_gap`` is the weight-decay gap of
    :class:`~xpids.attribution.influence.HessianDiagnostics`,
    ``sqrt(1 + (|grad l| / (weight_decay |Theta|))^2)`` when ``cosine`` is
    zero, so never below 1.
    """

    theta_norm: float
    loss_gradient_norm: float
    scaled_gradient: float
    cosine: float
    stationarity_gap: float

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return asdict(self)


def scale_diagnostics(classifier: GraphSageClassifier, train: GraphInputs) -> ScaleDiagnostics:
    """:class:`ScaleDiagnostics` of ``classifier``'s final layer on ``train``."""
    view = LastLayerView.of(classifier, train)
    theta = last_layer_parameters(classifier)
    weights = np.full(len(view.labels), 1.0 / len(view.labels))
    _, gradient = FinalLayerObjective(classifier, view, weights).value_and_gradient(theta)
    theta_norm, gradient_norm = float(np.linalg.norm(theta)), float(np.linalg.norm(gradient))
    cosine = float(gradient @ theta) / max(theta_norm * gradient_norm, 1e-300)
    decay = classifier.config.weight_decay * theta
    gap = float(np.linalg.norm(gradient + decay)) / max(float(np.linalg.norm(decay)), 1e-300)
    return ScaleDiagnostics(theta_norm, gradient_norm, gradient_norm * theta_norm, cosine, gap)


def with_last_layer(classifier: GraphSageClassifier, theta: np.ndarray) -> GraphSageClassifier:
    """A copy of ``classifier`` whose final layer is the flattened ``Theta`` (inverse of ``last_layer_parameters``)."""
    hidden, classes = classifier.config.hidden, classifier.config.classes
    stacked = np.asarray(theta, dtype=float).reshape(2 * hidden + 1, classes)
    params = {name: value.copy() for name, value in classifier.params.items()}
    params["W_l2"], params["W_r2"] = stacked[:hidden].copy(), stacked[hidden:-1].copy()
    params["b_l2"] = stacked[-1].copy()
    return classifier.at(params)


def stationary_classifier(
    classifier: GraphSageClassifier, train: GraphInputs, config: NewtonConfig = NewtonConfig()
) -> Tuple[GraphSageClassifier, OptimisationTrace]:
    """``classifier`` with its final layer re-optimised on the full window (see :meth:`FinalLayerObjective.for_removal`).

    The returned trace says whether a stationary point was reached.
    """
    view = LastLayerView.of(classifier, train)
    theta = last_layer_parameters(classifier)
    objective = FinalLayerObjective.for_removal(classifier, view, np.array([], dtype=np.int64), theta)
    theta, trace = newton_minimise(objective, theta, config)
    return with_last_layer(classifier, theta), trace


def stationary_detector(
    detector: FlashDetector, train: ProvenanceGraph, labels: Sequence[int], config: NewtonConfig = NewtonConfig()
) -> Tuple[FlashDetector, OptimisationTrace]:
    """A shallow copy of a fitted ``detector`` whose classifier has a stationary final layer."""
    classifier, trace = stationary_classifier(detector.classifier, GraphInputs.of(detector, train, labels), config)
    twin = copy.copy(detector)
    twin.classifier = classifier
    return twin, trace


def output_norm_ratio(classifier: GraphSageClassifier, train: GraphInputs) -> float:
    """Smallest ``|z_i| / (|phi_i| |Theta|)`` over training nodes: zero at the normalisation singularity."""
    view = LastLayerView.of(classifier, train)
    theta_norm = float(np.linalg.norm(last_layer_parameters(classifier)))
    ratios = np.linalg.norm(view.outputs, axis=1) / (np.linalg.norm(view.features, axis=1) * theta_norm)
    return float(ratios.min())


def target_scores(
    classifier: GraphSageClassifier, test_view: LastLayerView, theta: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """Anomaly scores ``1 - P(true type)`` of the target rows under final-layer parameters ``theta``."""
    z = test_view.features[rows] @ theta.reshape(test_view.features.shape[1], -1)
    probabilities = softmax(classifier.normalize_output(z)[0])
    return 1.0 - probabilities[np.arange(len(rows)), test_view.labels[rows]]


@dataclass(frozen=True)
class ReoptimisedAttribution:
    """Exact final-layer leave-group-out deltas, with how every unit's re-optimisation ended."""

    matrix: AttributionMatrix
    traces: List[OptimisationTrace]

    def summary(self) -> Dict[str, float]:
        """Fraction converged, mean and maximum iterations, and the largest final gradient norm."""
        iterations = [t.iterations for t in self.traces] or [0]
        return {
            "converged_fraction": float(np.mean([t.converged for t in self.traces])) if self.traces else 1.0,
            "mean_iterations": float(np.mean(iterations)),
            "max_iterations": int(max(iterations)),
            "max_gradient_norm": float(max((t.gradient_norm for t in self.traces), default=0.0)),
        }


def final_layer_leave_group_out(
    detector: FlashDetector,
    train: ProvenanceGraph,
    train_labels: Sequence[int],
    test: ProvenanceGraph,
    targets: Sequence[str],
    units: Sequence[TrainingUnit],
    config: NewtonConfig = NewtonConfig(),
) -> ReoptimisedAttribution:
    """Exact deltas ``s_{-u}(t) - s(t)`` from re-optimising only the final layer without each unit.

    ``detector``'s final layer should already be stationary (see
    :func:`stationary_detector`); its parameters are the starting point and
    its scores the baseline. ``refit_seconds`` holds each unit's
    re-optimisation time.
    """
    classifier = detector.classifier
    view = LastLayerView.of(classifier, GraphInputs.of(detector, train, train_labels))
    test_view = LastLayerView.of(classifier, GraphInputs.of(detector, test, test.class_labels()))
    index = test.node_index()
    target_rows = np.array([index[uuid] for uuid in targets], dtype=np.int64)
    theta = last_layer_parameters(classifier)
    baseline = target_scores(classifier, test_view, theta, target_rows)
    deltas = np.zeros((len(units), len(targets)))
    seconds: List[float] = []
    traces: List[OptimisationTrace] = []
    for u, unit in enumerate(units):
        started = time.perf_counter()
        objective = FinalLayerObjective.for_removal(classifier, view, unit_rows(train, unit), theta)
        reduced, trace = newton_minimise(objective, theta, config)
        deltas[u] = target_scores(classifier, test_view, reduced, target_rows) - baseline
        seconds.append(time.perf_counter() - started)
        traces.append(trace)
    ids = tuple(unit.unit_id for unit in units)
    return ReoptimisedAttribution(AttributionMatrix(ids, tuple(targets), baseline, deltas, tuple(seconds)), traces)
