"""Influence functions and representer points on the classifier's final layer.

Exact leave-group-out retraining (:mod:`xpids.attribution.loo`) refits the
detector once per training unit. Influence functions (Koh and Liang, 2017)
replace the refit by a second-order approximation around the fitted
parameters, and representer points (Yeh et al., 2018) by a decomposition of
the final layer; both need one fitted model and no checkpoints.

**The final layer as a linear model.** The second ``SAGEConv`` layer of
:class:`~xpids.sage.GraphSageClassifier` computes, for node ``i``,
``z_i = Theta^T phi_i`` with ``phi_i = [mean of in-neighbours' h1, h1_i, 1]``
and ``Theta`` the stacked ``W_l2``, ``W_r2`` and ``b_l2``. Holding the first
layer fixed, ``phi_i`` does not depend on ``Theta``, so every node's loss is
a function ``l_i(z_i)`` of a linear map of ``Theta``. Its gradient is the
outer product ``phi_i (dl_i/dz_i)^T`` and its Hessian the Kronecker product
``phi_i phi_i^T (x) A_i`` with ``A_i`` the ``classes x classes`` Hessian of
``l_i`` in ``z_i``. The whole final-layer Hessian is therefore built from
one forward pass, with no autograd framework.

**Objective.** :meth:`~xpids.sage.GraphSageClassifier.fit` adds
``weight_decay * theta`` to the gradient, so it descends
``L(theta) = (1/N) sum_i l_i + (weight_decay / 2) |theta|^2``, whose
final-layer Hessian is ``H = (1/N) sum_i phi_i phi_i^T (x) A_i +
weight_decay * I``.

**Estimates.** With ``g_u`` the gradient of unit ``u``'s share
``(1/N) sum_{i in u} l_i`` of the loss and ``grad s_t`` the gradient of
target ``t``'s anomaly score ``1 - P(true type)``, each estimate of
``delta[u, t] = s_without_u(t) - s(t)`` (the sign convention of
:mod:`xpids.attribution.loo`) is ``g_u^T P grad s_t``:

* :attr:`InfluenceVariant.INFLUENCE`: ``P = (H + damping * I)^{-1}``. At a
  minimiser of ``L``, removing ``u`` moves the parameters by about
  ``H^{-1} g_u``.
* :attr:`InfluenceVariant.NEWTON`: ``P = (H - H_u + damping * I)^{-1}`` with
  ``H_u`` the unit's own share of the Hessian, one Newton step on the
  objective without ``u``. For a quadratic objective this is the exact
  change in the minimiser, which the tests check against ridge regression
  refits.
* :attr:`InfluenceVariant.REPRESENTER`: ``P = I / weight_decay``. At a
  stationary point of ``L`` in ``Theta``, ``Theta = sum_i phi_i alpha_i^T``
  with ``alpha_i = -(dl_i/dz_i) / (weight_decay * N)``, so a target's output
  is ``sum_i alpha_i (phi_i . phi_t)`` and unit ``u`` contributes
  ``sum_{i in u} alpha_i (phi_i . phi_t)``. Taking that contribution away
  and following the score's gradient in ``z_t`` gives
  ``(1 / weight_decay) g_u . grad s_t``: the representer estimate ranks
  units exactly as a final-layer gradient inner product does.

**Caveats.** The per-node Hessians ``A_i`` are not positive semi-definite
(the output is L2-normalised and, by default, passed through two softmaxes),
so ``H`` can be indefinite; the spectrum is shifted to be non-negative before
``damping`` is added, and the shift is reported. The classifier is trained
for a fixed number of Adam epochs with dropout, so it is not at a stationary
point; :class:`HessianDiagnostics` reports how far it is. As with TracIn,
the estimates see only the classifier (here only its final layer): changes
to the token embedding, to the first layer and to the neighbourhood averages
of remaining nodes are ignored, and the loss keeps its ``1/N`` weights where
a refit renormalises over the remaining nodes.

Not responsible for: fitting the detector, or judging attributions (see
:mod:`xpids.attribution.agreement` and :mod:`xpids.attribution.quality`).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Dict, List, Sequence

import numpy as np

from xpids.attribution.loo import AttributionMatrix
from xpids.attribution.solvers import SolverConfig, extreme_eigenvalues, solve
from xpids.attribution.tracin import GraphInputs, unit_rows
from xpids.attribution.units import TrainingUnit
from xpids.detectors.flash import FlashDetector
from xpids.graph import ProvenanceGraph
from xpids.sage import GraphSageClassifier, softmax, softmax_backward


class InfluenceVariant(Enum):
    """Which matrix stands between a unit's loss gradient and a target's score gradient."""

    INFLUENCE = "influence"
    NEWTON = "influence_newton"
    REPRESENTER = "representer"


@dataclass(frozen=True)
class InfluenceConfig:
    """Damping added to the (spectrum-shifted) Hessian, finite-difference step and linear solver."""

    damping: float = 1e-3
    hessian_step: float = 1e-5
    solver: SolverConfig = field(default_factory=SolverConfig)

    def __post_init__(self) -> None:
        if self.damping < 0 or self.hessian_step <= 0:
            raise ValueError("damping must be non-negative and hessian_step positive")


@dataclass(frozen=True)
class HessianDiagnostics:
    """Conditions under which the influence and representer estimates were computed.

    ``min_eigenvalue`` and ``max_eigenvalue`` are those of the final-layer
    Hessian of the regularised objective; ``shift`` is what was added to make
    it positive semi-definite before ``damping``. ``stationarity_gap`` is the
    norm of the objective's final-layer gradient divided by the norm of its
    weight-decay term: zero at a stationary point, where the representer
    decomposition holds exactly.
    """

    parameters: int
    min_eigenvalue: float
    max_eigenvalue: float
    shift: float
    damping: float
    weight_decay: float
    stationarity_gap: float

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return asdict(self)


@dataclass(frozen=True)
class InfluenceResult:
    """Attribution matrices per variant, with the Hessian diagnostics they share."""

    matrices: Dict[InfluenceVariant, AttributionMatrix]
    diagnostics: HessianDiagnostics


@dataclass(frozen=True)
class LastLayerView:
    """The final layer of a fitted classifier on one graph, as a linear model.

    ``features[i]`` is ``phi_i`` (in-neighbour mean of the hidden layer, the
    node's own hidden vector, and a constant 1); ``outputs[i]`` is ``z_i``
    before L2 normalisation.
    """

    features: np.ndarray
    outputs: np.ndarray
    labels: np.ndarray

    @classmethod
    def of(cls, classifier: GraphSageClassifier, inputs: GraphInputs) -> "LastLayerView":
        """View of ``classifier``'s final layer on ``inputs`` (evaluation mode)."""
        cache = classifier.forward(inputs.features, inputs.structure)
        features = np.hstack([cache.agg2, cache.h1, np.ones((len(cache.h1), 1))])
        theta = last_layer_parameters(classifier).reshape(features.shape[1], -1)
        return cls(features, features @ theta, inputs.labels)

    @property
    def classes(self) -> int:
        """Number of output classes."""
        return self.outputs.shape[1]

    def parameter_gradients(self, output_gradients: np.ndarray) -> np.ndarray:
        """Per-node final-layer gradients ``phi_i (x) d_i``, one flattened row per node."""
        return (self.features[:, :, None] * output_gradients[:, None, :]).reshape(len(self.features), -1)


def last_layer_parameters(classifier: GraphSageClassifier) -> np.ndarray:
    """``W_l2``, ``W_r2`` and ``b_l2`` stacked as ``Theta`` and flattened row by row."""
    p = classifier.params
    return np.vstack([p["W_l2"], p["W_r2"], p["b_l2"][None, :]]).ravel()


def output_loss_gradients(classifier: GraphSageClassifier, outputs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Gradient of every node's own loss term with respect to its pre-normalisation output ``z_i``."""
    y, norms = classifier.normalize_output(outputs)
    _, grad_y = classifier.output_loss_gradient(softmax(y), labels, np.ones(len(labels)))
    return classifier.normalize_output_backward(y, norms, grad_y)


def output_score_gradients(classifier: GraphSageClassifier, outputs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Gradient of every node's anomaly score ``1 - P(true type)`` with respect to ``z_i``."""
    y, norms = classifier.normalize_output(outputs)
    probabilities = softmax(y)
    grad_p = np.zeros_like(probabilities)
    grad_p[np.arange(len(labels)), labels] = -1.0
    return classifier.normalize_output_backward(y, norms, softmax_backward(probabilities, grad_p))


def output_hessians(
    classifier: GraphSageClassifier, outputs: np.ndarray, labels: np.ndarray, step: float = 1e-5
) -> np.ndarray:
    """Hessian ``A_i`` of every node's loss term in ``z_i``, shape ``(nodes, classes, classes)``.

    Central differences of the analytic gradient, symmetrised. When the
    output is L2-normalised the loss depends on ``z_i`` only through
    ``z_i / |z_i|``, so each ``A_i`` satisfies ``A_i z_i = -dl_i/dz_i``.
    """
    classes = outputs.shape[1]
    hessians = np.zeros((len(outputs), classes, classes))
    for c in range(classes):
        offset = np.zeros(classes)
        offset[c] = step
        plus = output_loss_gradients(classifier, outputs + offset, labels)
        minus = output_loss_gradients(classifier, outputs - offset, labels)
        hessians[:, :, c] = (plus - minus) / (2 * step)
    return (hessians + hessians.transpose(0, 2, 1)) / 2


def weighted_loss_hessian(features: np.ndarray, hessians: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``sum_i weights_i phi_i phi_i^T (x) A_i`` as a square matrix over flattened ``Theta``."""
    size = features.shape[1] * hessians.shape[1]
    keep = np.flatnonzero(weights)
    phi = features[keep]
    blocks = np.einsum("nf,ncd,ng->fcgd", phi * weights[keep, None], hessians[keep], phi, optimize=True)
    return blocks.reshape(size, size)


def loss_hessian(features: np.ndarray, hessians: np.ndarray, rows: np.ndarray, total: int) -> np.ndarray:
    """``(1 / total) sum_{i in rows} phi_i phi_i^T (x) A_i`` as a square matrix over flattened ``Theta``."""
    weights = np.zeros(len(features))
    weights[np.asarray(rows, dtype=np.int64)] = 1.0 / total
    return weighted_loss_hessian(features, hessians, weights)


def influence_scores(
    unit_gradients: np.ndarray,
    target_gradients: np.ndarray,
    hessian: np.ndarray,
    damping: float,
    solver: SolverConfig = SolverConfig(),
) -> np.ndarray:
    """First-order influence ``g_u^T (H + damping I)^{-1} grad s_t``, shape ``(units, targets)``."""
    if len(target_gradients) == 0:
        return np.zeros((len(unit_gradients), 0))
    return unit_gradients @ solve(hessian, target_gradients.T, damping, solver)


def newton_scores(
    unit_gradients: np.ndarray,
    target_gradients: np.ndarray,
    hessian: np.ndarray,
    unit_hessians: Sequence[np.ndarray],
    damping: float,
) -> np.ndarray:
    """One Newton step per unit: ``grad s_t^T (H - H_u + shift_u I)^{-1} g_u``.

    ``shift_u`` is ``damping`` plus whatever makes ``H - H_u`` positive
    semi-definite (zero when it already is). With ``damping = 0`` and a
    quadratic objective this is the exact change of the minimiser.
    """
    out = np.zeros((len(unit_gradients), len(target_gradients)))
    for row, (gradient, own) in enumerate(zip(unit_gradients, unit_hessians)):
        reduced = hessian - own
        shift = damping + max(0.0, -extreme_eigenvalues(reduced)[0])
        out[row] = target_gradients @ solve(reduced, gradient, shift)
    return out


def representer_scores(unit_gradients: np.ndarray, target_gradients: np.ndarray, weight_decay: float) -> np.ndarray:
    """Representer-point estimate ``g_u . grad s_t / weight_decay``, shape ``(units, targets)``."""
    if weight_decay <= 0:
        raise ValueError("representer points need weight_decay > 0")
    return unit_gradients @ target_gradients.T / weight_decay


def diagnose(
    hessian: np.ndarray, gradient: np.ndarray, theta: np.ndarray, weight_decay: float, damping: float
) -> HessianDiagnostics:
    """:class:`HessianDiagnostics` of the regularised objective at ``theta`` (``gradient`` excludes weight decay)."""
    low, high = extreme_eigenvalues(hessian)
    decay = weight_decay * theta
    decay_norm = float(np.linalg.norm(decay))
    gap = float(np.linalg.norm(gradient + decay)) / decay_norm if decay_norm > 0 else float("inf")
    return HessianDiagnostics(len(theta), low, high, max(0.0, -low), damping, weight_decay, gap)


@dataclass(frozen=True)
class LastLayerSystem:
    """Everything the three estimates share: gradients, Hessians and the rows of each unit.

    ``unit_gradients[u]`` is ``g_u``, ``target_gradients[t]`` is
    ``grad s_t``, ``hessian`` is the regularised objective's final-layer
    Hessian, and ``node_hessians`` with ``features`` and ``rows`` rebuild any
    unit's own share ``H_u``.
    """

    features: np.ndarray
    node_hessians: np.ndarray
    rows: Sequence[np.ndarray]
    unit_gradients: np.ndarray
    target_gradients: np.ndarray
    mean_gradient: np.ndarray
    hessian: np.ndarray

    def unit_hessians(self) -> List[np.ndarray]:
        """Each unit's share ``H_u`` of the loss Hessian, in unit order."""
        total = len(self.features)
        return [loss_hessian(self.features, self.node_hessians, r, total) for r in self.rows]


def target_score_gradients(classifier: GraphSageClassifier, test: GraphInputs, target_rows: np.ndarray) -> np.ndarray:
    """Final-layer gradient of each target row's anomaly score, one flattened row per target."""
    view = LastLayerView.of(classifier, test)
    return view.parameter_gradients(output_score_gradients(classifier, view.outputs, view.labels))[target_rows]


def build_system(
    classifier: GraphSageClassifier,
    train: GraphInputs,
    test: GraphInputs,
    rows: Sequence[np.ndarray],
    target_rows: np.ndarray,
    hessian_step: float = 1e-5,
) -> LastLayerSystem:
    """Gradients and Hessians of ``classifier``'s final layer for the given unit and target rows."""
    view = LastLayerView.of(classifier, train)
    total = len(view.labels)
    node_gradients = view.parameter_gradients(output_loss_gradients(classifier, view.outputs, view.labels)) / total
    size = node_gradients.shape[1]
    unit_gradients = np.array([node_gradients[r].sum(axis=0) for r in rows]).reshape(len(rows), size)
    node_hessians = output_hessians(classifier, view.outputs, view.labels, hessian_step)
    hessian = loss_hessian(view.features, node_hessians, np.arange(total), total)
    hessian += classifier.config.weight_decay * np.eye(size)
    targets = target_score_gradients(classifier, test, target_rows)
    return LastLayerSystem(
        view.features, node_hessians, rows, unit_gradients, targets, node_gradients.sum(axis=0), hessian
    )


def estimate(
    system: LastLayerSystem, variant: InfluenceVariant, diagnostics: HessianDiagnostics, config: InfluenceConfig
) -> np.ndarray:
    """One variant's ``(units, targets)`` estimates from a prepared system."""
    g, s = system.unit_gradients, system.target_gradients
    match variant:
        case InfluenceVariant.INFLUENCE:
            return influence_scores(g, s, system.hessian, diagnostics.shift + config.damping, config.solver)
        case InfluenceVariant.NEWTON:
            return newton_scores(g, s, system.hessian, system.unit_hessians(), config.damping)
        case InfluenceVariant.REPRESENTER:
            return representer_scores(g, s, diagnostics.weight_decay)


def last_layer_influence(
    detector: FlashDetector,
    train: ProvenanceGraph,
    train_labels: Sequence[int],
    test: ProvenanceGraph,
    targets: Sequence[str],
    units: Sequence[TrainingUnit],
    config: InfluenceConfig = InfluenceConfig(),
) -> InfluenceResult:
    """Influence, Newton-step and representer estimates of every unit's leave-group-out delta.

    ``detector`` must already be fitted on ``train``. Each matrix's
    ``baseline`` holds the fitted detector's target scores and
    ``refit_seconds`` that variant's time per unit, including the gradients
    and Hessian all variants share.
    """
    classifier = detector.classifier
    started = time.perf_counter()
    index = test.node_index()
    target_rows = np.array([index[uuid] for uuid in targets], dtype=np.int64)
    system = build_system(
        classifier,
        GraphInputs.of(detector, train, train_labels),
        GraphInputs.of(detector, test, test.class_labels()),
        [unit_rows(train, unit) for unit in units],
        target_rows,
        config.hessian_step,
    )
    theta = last_layer_parameters(classifier)
    diagnostics = diagnose(system.hessian, system.mean_gradient, theta, classifier.config.weight_decay, config.damping)
    shared = time.perf_counter() - started
    scores = detector.score_by_node(test)
    baseline = np.array([scores[uuid] for uuid in targets], dtype=float)
    ids = tuple(unit.unit_id for unit in units)
    matrices = {}
    for variant in InfluenceVariant:
        started = time.perf_counter()
        deltas = estimate(system, variant, diagnostics, config)
        per_unit = (shared + time.perf_counter() - started) / max(len(units), 1)
        matrices[variant] = AttributionMatrix(ids, tuple(targets), baseline, deltas, (per_unit,) * len(units))
    return InfluenceResult(matrices, diagnostics)
