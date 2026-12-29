"""Influence functions and an exact re-optimisation reference over all classifier parameters.

On 2026-12-16 influence functions restricted to the final layer reproduced an
exact re-optimisation of that layer almost perfectly, but the re-optimised
final layer itself agreed with leave-group-out retraining only at about
0.48: the restriction to the final layer, not the second-order
approximation, was the bottleneck. This module lifts the restriction. Its
objects cover every parameter of :class:`~xpids.sage.GraphSageClassifier`
(both ``SAGEConv`` layers, 2147 parameters for 30-dimensional features and
32 hidden units), with the token embedding held fixed as in
:class:`~xpids.detectors.flash.FrozenEmbeddingFlash`.

**Objective.** :meth:`~xpids.sage.GraphSageClassifier.fit` descends
``L(theta) = sum_i w_i l_i(theta) + (weight_decay / 2) |theta|^2`` with
``w_i = 1/N``, on dropout-masked forward passes. :class:`ClassifierObjective`
is the same objective in evaluation mode (no dropout), with arbitrary node
weights. Its gradient is the classifier's own backward pass; its Hessian is
taken by central differences of that gradient, ``2P`` gradient evaluations
for ``P`` parameters, and symmetrised. The first layer's ReLU makes ``L``
piecewise smooth, so the Hessian exists almost everywhere and the
difference quotient averages the two sides of a kink it straddles.
:meth:`ClassifierObjective.gauss_newton` gives the generalised Gauss-Newton
matrix ``sum_i w_i J_i^T A_i J_i + weight_decay * I``, with ``J_i`` the
Jacobian of node ``i``'s pre-softmax output and ``A_i`` the Hessian of its
loss in that output, which is positive semi-definite whenever every ``A_i``
is (single softmax with cross-entropy).

**No stationary point for the notebooks' first layer.** The first
``SAGEConv`` layer is L2-normalised (``normalize=True``), so the loss is
invariant to rescaling the first layer's parameters, its gradient there is
orthogonal to them, and weight decay can always lower the objective by
shrinking them: as for the normalised final layer
(:mod:`xpids.attribution.reoptimise`), the stationarity gap restricted to
the first layer is at least 1 (:func:`layer_scale`). A stationary point of
the whole objective exists only without that normalisation
(``SageConfig.normalize_hidden=False``), and Newton-type methods converge
quickly only with a smooth activation (``activation="softplus"``), because
the ReLU's kinks make the Hessian jump.

**Exact reference.** :func:`classifier_leave_group_out` re-optimises all
parameters without each unit, warm-started at a stationary point of the
full-window objective (:func:`stationary_detector`), and records the change
in each target's anomaly score ``1 - P(true type)``. Two ways to remove a
unit (:class:`Removal`):

* :attr:`Removal.LOSS_TERMS` drops the unit's loss terms (the rows of
  :func:`~xpids.attribution.tracin.unit_rows`) and re-weights the rest to a
  mean, keeping the graph, and so every remaining node's neighbourhood
  average, as it was. This is the quantity influence functions linearise.
* :attr:`Removal.GRAPH` removes the unit from the provenance graph
  (:func:`~xpids.attribution.units.remove_unit`) and recomputes features,
  edges and labels, exactly as a leave-group-out refit sees it.

Each re-optimisation is a quasi-Newton descent with the full-window Hessian
as a fixed metric (:func:`fixed_metric_minimise`): the metric is
factorised once and every unit's descent needs only gradients. It converges
to the same stationary point as Newton's method, only more slowly when the
unit's removal changes the curvature much; each unit's
:class:`~xpids.attribution.reoptimise.OptimisationTrace` records whether the
gradient tolerance was met.

**Estimates.** With ``g_u`` the gradient of unit ``u``'s share
``(1/N) sum_{i in u} l_i`` of the loss (:func:`~xpids.attribution.tracin.unit_loss_gradients`)
and ``grad s_t`` the gradient of target ``t``'s anomaly score, the
influence estimate of ``delta[u, t] = s_without_u(t) - s(t)`` is
``g_u^T (M + damping I)^{-1} grad s_t`` with ``M`` the Hessian
(:attr:`Curvature.HESSIAN`, shifted to be positive semi-definite where it is
not) or the Gauss-Newton matrix (:attr:`Curvature.GAUSS_NEWTON`). Because
every refit re-weights the remaining loss terms to a mean, the unit
gradient is by default corrected for that re-weighting
(:func:`renormalised_gradients`); the correction is proportional to the
weight decay times the parameters and grows with the unit's size.

Not responsible for: fitting the detector or the token embedding,
retraining from scratch (see :mod:`xpids.attribution.loo`), or judging
attributions (see :mod:`xpids.attribution.agreement` and
:mod:`xpids.attribution.quality`).
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from xpids.attribution.loo import AttributionMatrix
from xpids.attribution.reoptimise import NewtonConfig, OptimisationTrace, ReoptimisedAttribution, newton_minimise
from xpids.attribution.solvers import solve
from xpids.attribution.tracin import GraphInputs, flatten, score_gradients, unit_loss_gradients, unit_rows
from xpids.attribution.units import TrainingUnit, remove_unit
from xpids.detectors.flash import FlashDetector
from xpids.graph import ProvenanceGraph
from xpids.sage import GraphSageClassifier, Params, softmax


class Removal(Enum):
    """How the exact reference takes a unit out of the training window."""

    LOSS_TERMS = "loss_terms"
    GRAPH = "graph"


class Curvature(Enum):
    """Which curvature matrix an influence estimate inverts."""

    HESSIAN = "hessian"
    GAUSS_NEWTON = "gauss_newton"


def unflatten(vector: np.ndarray, like: Params) -> Params:
    """Inverse of :func:`~xpids.attribution.tracin.flatten`: a parameter dict shaped like ``like``."""
    params: Params = {}
    offset = 0
    for name in sorted(like):
        size = like[name].size
        params[name] = np.asarray(vector[offset : offset + size], dtype=float).reshape(like[name].shape).copy()
        offset += size
    if offset != len(vector):
        raise ValueError(f"vector has {len(vector)} entries, parameters need {offset}")
    return params


def mean_weights(total: int, removed: np.ndarray) -> np.ndarray:
    """Weights ``1 / (total - |removed|)`` on every row not in ``removed``, zero on the removed rows."""
    weights = np.ones(total)
    weights[np.asarray(removed, dtype=np.int64)] = 0.0
    kept = weights.sum()
    if kept == 0:
        raise ValueError("cannot remove every training node")
    return weights / kept


class ClassifierObjective:
    """The classifier's regularised training objective in evaluation mode, over all parameters.

    ``theta`` is the flattened parameter vector (sorted parameter names).
    Satisfies :class:`xpids.attribution.reoptimise.Objective`.

    Not responsible for: dropout (the objective is deterministic) or the
    token embedding (``inputs`` holds fixed node features).
    """

    def __init__(
        self,
        classifier: GraphSageClassifier,
        inputs: GraphInputs,
        weights: np.ndarray,
        hessian_step: float = 1e-5,
    ) -> None:
        if len(weights) != len(inputs.labels):
            raise ValueError("one weight per node is required")
        self.classifier = classifier
        self.inputs = inputs
        self.weights = np.asarray(weights, dtype=float)
        self.hessian_step = hessian_step

    @classmethod
    def mean(
        cls, classifier: GraphSageClassifier, inputs: GraphInputs, removed: Optional[np.ndarray] = None
    ) -> "ClassifierObjective":
        """The mean loss over every node not in ``removed`` (all nodes by default)."""
        rows = np.array([], dtype=np.int64) if removed is None else removed
        return cls(classifier, inputs, mean_weights(len(inputs.labels), rows))

    def twin(self, theta: np.ndarray) -> GraphSageClassifier:
        """The classifier with parameters ``theta``."""
        return self.classifier.at(unflatten(theta, self.classifier.params))

    def value_and_gradient(self, theta: np.ndarray) -> Tuple[float, np.ndarray]:
        twin = self.twin(theta)
        cache = twin.forward(self.inputs.features, self.inputs.structure)
        loss, grad_y2 = twin.output_loss_gradient(cache.probabilities, self.inputs.labels, self.weights)
        gradient = flatten(twin.backward(cache, self.inputs.structure, grad_y2))
        decay = self.classifier.config.weight_decay
        return loss + 0.5 * decay * float(theta @ theta), gradient + decay * theta

    def hessian(self, theta: np.ndarray) -> np.ndarray:
        """Central-difference Hessian of the gradient, symmetrised."""
        size, step = len(theta), self.hessian_step
        columns = np.zeros((size, size))
        for j in range(size):
            offset = np.zeros(size)
            offset[j] = step
            plus = self.value_and_gradient(theta + offset)[1]
            minus = self.value_and_gradient(theta - offset)[1]
            columns[:, j] = (plus - minus) / (2 * step)
        return (columns + columns.T) / 2

    def output_jacobians(self, theta: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """``d y2_i / d theta`` of every row, shape ``(rows, classes, parameters)``."""
        twin = self.twin(theta)
        cache = twin.forward(self.inputs.features, self.inputs.structure)
        classes = cache.y2.shape[1]
        out = np.zeros((len(rows), classes, len(theta)))
        for n, row in enumerate(rows):
            for c in range(classes):
                seed = np.zeros_like(cache.y2)
                seed[row, c] = 1.0
                out[n, c] = flatten(twin.backward(cache, self.inputs.structure, seed))
        return out

    def output_hessians(self, theta: np.ndarray, rows: np.ndarray, step: float = 1e-5) -> np.ndarray:
        """Hessian of each row's loss term in its pre-softmax output ``y2_i``, central differences."""
        twin = self.twin(theta)
        y2 = twin.forward(self.inputs.features, self.inputs.structure).y2[rows]
        labels, ones = self.inputs.labels[rows], np.ones(len(rows))
        classes = y2.shape[1]
        hessians = np.zeros((len(rows), classes, classes))
        for c in range(classes):
            offset = np.zeros(classes)
            offset[c] = step
            plus = twin.output_loss_gradient(softmax(y2 + offset), labels, ones)[1]
            minus = twin.output_loss_gradient(softmax(y2 - offset), labels, ones)[1]
            hessians[:, :, c] = (plus - minus) / (2 * step)
        return (hessians + hessians.transpose(0, 2, 1)) / 2

    def gauss_newton(self, theta: np.ndarray) -> np.ndarray:
        """``sum_i w_i J_i^T A_i J_i + weight_decay * I`` over the rows with non-zero weight."""
        rows = np.flatnonzero(self.weights)
        jacobians = self.output_jacobians(theta, rows)
        hessians = self.output_hessians(theta, rows)
        matrix = np.einsum("n,ncp,ncd,ndq->pq", self.weights[rows], jacobians, hessians, jacobians, optimize=True)
        return (matrix + matrix.T) / 2 + self.classifier.config.weight_decay * np.eye(len(theta))

    def retract(self, theta: np.ndarray) -> np.ndarray:
        return theta


@dataclass(frozen=True)
class FixedMetric:
    """A symmetric matrix factorised once, with eigenvalues raised to at least ``min_curvature``.

    ``direction(g)`` is ``-M^{-1} g`` for the raised matrix ``M``, which is
    positive definite, so the direction descends whenever ``g`` is non-zero.
    """

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray

    @classmethod
    def of(cls, matrix: np.ndarray, min_curvature: float) -> "FixedMetric":
        values, vectors = np.linalg.eigh(matrix)
        return cls(np.maximum(values, min_curvature), vectors)

    def direction(self, gradient: np.ndarray) -> np.ndarray:
        return -self.eigenvectors @ ((self.eigenvectors.T @ gradient) / self.eigenvalues)


def fixed_metric_minimise(
    objective: ClassifierObjective, theta: np.ndarray, metric: FixedMetric, config: NewtonConfig = NewtonConfig()
) -> Tuple[np.ndarray, OptimisationTrace]:
    """Descent along ``-M^{-1} g`` for a fixed metric ``M``, with an Armijo backtracking line search.

    Stops when the gradient norm is at most ``config.gradient_tolerance``,
    after ``config.max_iterations`` steps, or when the line search fails.
    """
    theta = np.array(theta, dtype=float)
    value, gradient = objective.value_and_gradient(theta)
    for iteration in range(config.max_iterations + 1):
        norm = float(np.linalg.norm(gradient))
        if norm <= config.gradient_tolerance:
            return theta, OptimisationTrace(iteration, value, norm, True)
        if iteration == config.max_iterations:
            break
        direction = metric.direction(gradient)
        slope, t, accepted = float(gradient @ direction), 1.0, None
        for _ in range(config.max_backtracks):
            candidate_value, candidate_gradient = objective.value_and_gradient(theta + t * direction)
            if candidate_value <= value + config.armijo * t * slope:
                accepted = (theta + t * direction, candidate_value, candidate_gradient)
                break
            t *= config.backtrack
        if accepted is None:
            break
        theta, value, gradient = accepted
    return theta, OptimisationTrace(iteration, value, norm, False)


@dataclass(frozen=True)
class CurvatureDiagnostics:
    """Spectrum of a curvature matrix and how far the parameters are from a stationary point.

    ``stationarity_gap`` is ``|grad L| / |weight_decay * theta|`` of the full
    regularised objective: zero at a stationary point.
    """

    parameters: int
    min_eigenvalue: float
    max_eigenvalue: float
    negative_eigenvalues: int
    gradient_norm: float
    stationarity_gap: float

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return asdict(self)


def diagnose(matrix: np.ndarray, gradient: np.ndarray, theta: np.ndarray, weight_decay: float) -> CurvatureDiagnostics:
    """:class:`CurvatureDiagnostics` of ``matrix`` with the full objective's ``gradient`` at ``theta``."""
    values = np.linalg.eigvalsh(matrix)
    decay = float(np.linalg.norm(weight_decay * theta))
    norm = float(np.linalg.norm(gradient))
    gap = norm / decay if decay > 0 else float("inf")
    return CurvatureDiagnostics(len(theta), float(values[0]), float(values[-1]), int((values < 0).sum()), norm, gap)


def detector_inputs(detector: FlashDetector, graph: ProvenanceGraph, observed: Dict[str, int]) -> GraphInputs:
    """Classifier inputs of ``graph`` under ``detector``'s embedding, labelled from ``observed``."""
    return GraphInputs.of(detector, graph, [observed[uuid] for uuid in graph.node_order()])


def with_parameters(detector: FlashDetector, theta: np.ndarray) -> FlashDetector:
    """A shallow copy of ``detector`` whose classifier has the flattened parameters ``theta``."""
    twin = copy.copy(detector)
    twin.classifier = detector.classifier.at(unflatten(theta, detector.classifier.params))
    return twin


def stationary_detector(
    detector: FlashDetector, train: ProvenanceGraph, labels: Sequence[int], config: NewtonConfig = NewtonConfig()
) -> Tuple[FlashDetector, OptimisationTrace]:
    """``detector`` with every classifier parameter moved to a stationary point of the full-window objective.

    Newton's method from the fitted parameters, with the central-difference
    Hessian shifted to be positive definite where it is not.
    """
    objective = ClassifierObjective.mean(detector.classifier, GraphInputs.of(detector, train, labels))
    theta, trace = newton_minimise(objective, flatten(detector.classifier.params), config)
    return with_parameters(detector, theta), trace


def target_scores(classifier: GraphSageClassifier, test: GraphInputs, rows: np.ndarray) -> np.ndarray:
    """Anomaly scores ``1 - P(true type)`` of the target rows."""
    probabilities = classifier.forward(test.features, test.structure).probabilities
    return 1.0 - probabilities[rows, test.labels[rows]]


def removal_objective(
    detector: FlashDetector,
    train: ProvenanceGraph,
    observed: Dict[str, int],
    full: GraphInputs,
    unit: TrainingUnit,
    removal: Removal,
) -> ClassifierObjective:
    """The objective a unit's exact re-optimisation minimises under ``removal``."""
    match removal:
        case Removal.LOSS_TERMS:
            return ClassifierObjective.mean(detector.classifier, full, unit_rows(train, unit))
        case Removal.GRAPH:
            reduced = remove_unit(train, unit)
            return ClassifierObjective.mean(detector.classifier, detector_inputs(detector, reduced, observed))


def classifier_leave_group_out(
    detector: FlashDetector,
    train: ProvenanceGraph,
    train_labels: Sequence[int],
    test: ProvenanceGraph,
    targets: Sequence[str],
    units: Sequence[TrainingUnit],
    removal: Removal,
    metric: FixedMetric,
    config: NewtonConfig = NewtonConfig(),
) -> ReoptimisedAttribution:
    """Exact deltas ``s_{-u}(t) - s(t)`` from re-optimising every classifier parameter without each unit.

    ``detector``'s classifier should be stationary on ``train`` (see
    :func:`stationary_detector`); its parameters are every unit's starting
    point and its scores the baseline. ``metric`` is usually the full-window
    Hessian there. ``refit_seconds`` holds each unit's re-optimisation time.
    """
    observed = dict(zip(train.node_order(), train_labels))
    full = GraphInputs.of(detector, train, train_labels)
    test_inputs = GraphInputs.of(detector, test, test.class_labels())
    index = test.node_index()
    rows = np.array([index[uuid] for uuid in targets], dtype=np.int64)
    theta = flatten(detector.classifier.params)
    baseline = target_scores(detector.classifier, test_inputs, rows)
    deltas = np.zeros((len(units), len(targets)))
    seconds: List[float] = []
    traces: List[OptimisationTrace] = []
    for u, unit in enumerate(units):
        started = time.perf_counter()
        objective = removal_objective(detector, train, observed, full, unit, removal)
        reduced, trace = fixed_metric_minimise(objective, theta, metric, config)
        deltas[u] = target_scores(objective.twin(reduced), test_inputs, rows) - baseline
        seconds.append(time.perf_counter() - started)
        traces.append(trace)
    ids = tuple(unit.unit_id for unit in units)
    return ReoptimisedAttribution(AttributionMatrix(ids, tuple(targets), baseline, deltas, tuple(seconds)), traces)


FIRST_LAYER = ("W_l1", "W_r1", "b_l1")


@dataclass(frozen=True)
class LayerScale:
    """Whether the loss is invariant to rescaling one layer, and what that does to weight decay.

    ``cosine`` is between the layer's mean-loss gradient (without weight
    decay) and its parameters: zero when the loss is invariant to rescaling
    them. ``stationarity_gap`` is ``|g + weight_decay * w| / |weight_decay * w|``
    restricted to the layer, which is at least 1 whenever ``cosine`` is zero.
    """

    parameter_norm: float
    gradient_norm: float
    cosine: float
    stationarity_gap: float

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return asdict(self)


def layer_scale(classifier: GraphSageClassifier, train: GraphInputs, names: Sequence[str] = FIRST_LAYER) -> LayerScale:
    """:class:`LayerScale` of the parameters ``names`` (the first layer by default)."""
    _, grads = classifier.loss_and_gradients(train.features, train.structure, train.labels)
    weights = np.concatenate([classifier.params[n].ravel() for n in names])
    gradient = np.concatenate([grads[n].ravel() for n in names])
    w_norm, g_norm = float(np.linalg.norm(weights)), float(np.linalg.norm(gradient))
    cosine = float(gradient @ weights) / max(w_norm * g_norm, 1e-300)
    decay = classifier.config.weight_decay * weights
    gap = float(np.linalg.norm(gradient + decay)) / max(float(np.linalg.norm(decay)), 1e-300)
    return LayerScale(w_norm, g_norm, cosine, gap)


@dataclass(frozen=True)
class CurvatureSystem:
    """Curvature matrices of one fitted classifier on its training window, with their spectra.

    ``matrices`` holds the regularised Hessian, the Gauss-Newton matrix or
    both, at the classifier's parameters, ``diagnostics`` their spectra and the
    distance from a stationary point, and ``seconds`` each matrix's time.
    """

    matrices: Dict[Curvature, np.ndarray]
    diagnostics: Dict[Curvature, CurvatureDiagnostics]
    seconds: Dict[Curvature, float]


def curvature_system(
    classifier: GraphSageClassifier, train: GraphInputs, curvatures: Sequence[Curvature] = tuple(Curvature)
) -> CurvatureSystem:
    """The requested curvature matrices of the mean-loss objective at ``classifier``'s parameters.

    The Hessian needs two gradients per parameter, which makes it by far the
    slower of the two; leave it out when only Gauss-Newton influence is used.
    """
    objective = ClassifierObjective.mean(classifier, train)
    theta = flatten(classifier.params)
    gradient = objective.value_and_gradient(theta)[1]
    matrices: Dict[Curvature, np.ndarray] = {}
    seconds: Dict[Curvature, float] = {}
    builders = {Curvature.HESSIAN: objective.hessian, Curvature.GAUSS_NEWTON: objective.gauss_newton}
    for curvature in curvatures:
        started = time.perf_counter()
        matrices[curvature] = builders[curvature](theta)
        seconds[curvature] = time.perf_counter() - started
    decay = classifier.config.weight_decay
    diagnostics = {c: diagnose(m, gradient, theta, decay) for c, m in matrices.items()}
    return CurvatureSystem(matrices, diagnostics, seconds)


def influence_matrix(
    unit_gradients: np.ndarray, target_gradients: np.ndarray, system: CurvatureSystem, curvature: Curvature, damping: float
) -> np.ndarray:
    """``g_u^T (M + shift + damping)^{-1} grad s_t``; ``shift`` makes ``M`` positive semi-definite."""
    if len(target_gradients) == 0:
        return np.zeros((len(unit_gradients), 0))
    shift = max(0.0, -system.diagnostics[curvature].min_eigenvalue)
    return unit_gradients @ solve(system.matrices[curvature], target_gradients.T, shift + damping)


def renormalised_gradients(
    unit_gradients: np.ndarray, sizes: Sequence[int], total: int, theta: np.ndarray, weight_decay: float
) -> np.ndarray:
    """Unit gradients corrected for re-weighting the remaining loss terms to a mean.

    Without ``u``'s ``k`` rows the objective is
    ``(N / (N - k)) (D - D_u) + (weight_decay / 2) |theta|^2`` with ``D`` the
    mean loss and ``D_u`` the unit's share. At a stationary point of the full
    objective (``grad D = -weight_decay * theta``) its gradient is
    ``-(N / (N - k)) g_u - (k / (N - k)) weight_decay * theta``, so the
    first-order parameter change is ``H^{-1}`` times
    ``(N / (N - k)) g_u + (k / (N - k)) weight_decay * theta``.
    """
    k = np.asarray(sizes, dtype=float)[:, None]
    return (total / (total - k)) * unit_gradients + (k / (total - k)) * weight_decay * theta[None, :]


def whole_classifier_influence(
    detector: FlashDetector,
    train: ProvenanceGraph,
    train_labels: Sequence[int],
    test: ProvenanceGraph,
    targets: Sequence[str],
    units: Sequence[TrainingUnit],
    system: CurvatureSystem,
    dampings: Sequence[float],
    renormalise: bool = True,
) -> Dict[Tuple[Curvature, float], AttributionMatrix]:
    """Influence estimates for each of ``system``'s curvature matrices and every damping, keyed ``(curvature, damping)``.

    ``system`` must come from ``detector``'s classifier on ``train``. With
    ``renormalise`` the unit gradients include the re-weighting of the
    remaining loss terms to a mean (:func:`renormalised_gradients`), as in
    every refit; without it each unit keeps its ``1/N`` share, as in
    :mod:`xpids.attribution.influence`. Each matrix's ``refit_seconds`` is
    the time of the gradients, the curvature matrix and the solve, shared
    evenly across units.
    """
    classifier = detector.classifier
    index = test.node_index()
    started = time.perf_counter()
    rows = [unit_rows(train, unit) for unit in units]
    inputs = GraphInputs.of(detector, train, train_labels)
    unit_grads = unit_loss_gradients(classifier, inputs, rows)
    if renormalise:
        theta = flatten(classifier.params)
        sizes = [len(r) for r in rows]
        unit_grads = renormalised_gradients(unit_grads, sizes, len(inputs.labels), theta, classifier.config.weight_decay)
    target_grads = score_gradients(
        classifier, GraphInputs.of(detector, test, test.class_labels()), [index[uuid] for uuid in targets]
    )
    gradient_seconds = time.perf_counter() - started
    scores = detector.score_by_node(test)
    baseline = np.array([scores[uuid] for uuid in targets], dtype=float)
    ids = tuple(unit.unit_id for unit in units)
    out: Dict[Tuple[Curvature, float], AttributionMatrix] = {}
    for curvature in system.matrices:
        for damping in dampings:
            started = time.perf_counter()
            deltas = influence_matrix(unit_grads, target_grads, system, curvature, damping)
            spent = gradient_seconds + system.seconds[curvature] + time.perf_counter() - started
            per_unit = spent / max(len(units), 1)
            out[(curvature, damping)] = AttributionMatrix(ids, tuple(targets), baseline, deltas, (per_unit,) * len(units))
    return out
