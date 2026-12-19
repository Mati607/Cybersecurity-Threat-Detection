"""TRAK-style attribution with random projections of per-example margin gradients.

TRAK (Park et al., 2023) linearises a trained model around its parameters,
treats the linearised model as a logistic regression on the parameter
gradients of each example's correct-class margin, and estimates the effect
of removing a training example with one Newton step of that regression. To
make the regression small it projects the gradients to ``k`` dimensions with
a random matrix, and to reduce the variance that comes from training it
averages over an ensemble of independently trained models.

With ``phi_i = P^T grad f_i`` the projected margin gradient of training
example ``i`` (:mod:`xpids.attribution.margins`), ``psi_t = P^T grad f_t``
that of target ``t``, ``Phi`` the matrix of all ``phi_i`` and
``q_i = 1 - p_i[y_i]``, the score of example ``i`` for target ``t`` is

    ``tau[t, i] = mean_m(psi_t^T (Phi^T W Phi + lambda I)^{-1} phi_i) * mean_m(q_i)``,

where ``m`` runs over the ensemble's models, each with its own projection,
and the two averages are taken separately as in the original method.
``tau[t, i]`` estimates how much training on ``i`` raised the target's
margin, so removing ``i`` changes the margin by about ``-tau[t, i]``.

Choices this module exposes (:class:`TrakConfig`):

* ``projection_dim``: ``k``; 0 keeps the gradients unprojected. A square
  projection gives the same scores as none when ``lambda = 0``, since the
  projection matrix cancels.
* ``models``: the ensemble size.
* ``reweight``: TRAK's ``q_i``; without it every example has weight 1.
* ``gram``: :attr:`GramWeighting.UNIFORM` is TRAK's ``W = I``;
  :attr:`GramWeighting.FISHER` keeps the logistic regression's curvature
  ``W = diag(p_i (1 - p_i))``, with which (and ``lambda`` equal to an L2
  penalty) the score is the one-step Newton leave-one-out estimate of an
  L2-regularised logistic regression on the features.
* ``damping``: ``lambda``, relative to the mean diagonal entry of the
  undamped matrix unless ``relative_damping`` is off. It is needed whenever
  ``k`` exceeds the number of training examples, because ``Phi^T W Phi``
  is then singular.

Units: a training unit's score is the sum of its examples' scores, the
examples being the nodes that disappear with it (see
:func:`~xpids.attribution.tracin.unit_rows`). Scores are converted to the
anomaly score ``s = 1 - p[y]`` with ``d s / d f = -p (1 - p)``
(:func:`score_deltas`), so they share the sign convention and, to first
order, the scale of :mod:`xpids.attribution.loo`.

The original method also soft-thresholds the scores; that sparsification is
not implemented here.

:func:`trak` applies all of this to the FLASH-style detector's GraphSAGE
classifier, with the token embedding held fixed: every training node is a
training example, every malicious test process a target, and the ensemble
consists of the explained detector plus classifier-only refits that share its
embedding (:class:`~xpids.detectors.flash.FrozenEmbeddingFlash`). As for
TracIn, the estimate sees only the classifier and ignores how removing a
unit changes the remaining nodes' neighbourhood averages.

Not responsible for: fitting the ensemble's detectors or judging attributions (see
:mod:`xpids.attribution.agreement` and :mod:`xpids.attribution.datamodels`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Sequence, Tuple

import numpy as np

from xpids.attribution.loo import AttributionMatrix
from xpids.attribution.margins import label_probabilities, node_margin_gradients
from xpids.attribution.tracin import GraphInputs, unit_rows
from xpids.attribution.units import TrainingUnit
from xpids.detectors.flash import FlashDetector
from xpids.graph import ProvenanceGraph


class GramWeighting(Enum):
    """Weights of the training examples in the matrix TRAK inverts."""

    UNIFORM = "uniform"
    FISHER = "fisher"


@dataclass(frozen=True)
class TrakConfig:
    """One TRAK estimate's settings; see the module docstring."""

    projection_dim: int = 0
    models: int = 1
    reweight: bool = True
    gram: GramWeighting = GramWeighting.UNIFORM
    damping: float = 1e-3
    relative_damping: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "gram", GramWeighting(self.gram))
        if self.projection_dim < 0 or self.models < 1 or self.damping < 0:
            raise ValueError("projection_dim and damping must be non-negative and models at least 1")

    def name(self) -> str:
        """Short identifier, for example ``trak_k64_m5`` or ``trak_full_m1_fisher_noq_d0.01``."""
        k = f"k{self.projection_dim}" if self.projection_dim else "full"
        parts = [f"trak_{k}_m{self.models}"]
        if self.gram is GramWeighting.FISHER:
            parts.append("fisher")
        if not self.reweight:
            parts.append("noq")
        if self.damping != 1e-3 or not self.relative_damping:
            parts.append(f"d{self.damping:g}" + ("" if self.relative_damping else "abs"))
        return "_".join(parts)


@dataclass(frozen=True)
class ModelFeatures:
    """One model's margin gradients and label probabilities on the training examples and the targets.

    ``train`` is ``(N, P)``, ``targets`` is ``(T, P)``; ``train_probability``
    and ``target_probability`` hold ``p[y]`` per row. ``seconds`` is the
    time it took to compute them.
    """

    train: np.ndarray
    targets: np.ndarray
    train_probability: np.ndarray
    target_probability: np.ndarray
    seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.train.shape[0] != len(self.train_probability):
            raise ValueError("train gradients and probabilities differ in length")
        if self.targets.shape[0] != len(self.target_probability):
            raise ValueError("target gradients and probabilities differ in length")
        if self.train.shape[1] != self.targets.shape[1]:
            raise ValueError("train and target gradients have different widths")


def gaussian_projection(dim: int, k: int, seed: int) -> np.ndarray:
    """A ``(dim, k)`` matrix of independent ``N(0, 1/k)`` entries, so that projection preserves norms on average."""
    return np.random.default_rng(seed).normal(scale=1.0 / np.sqrt(k), size=(dim, k))


def projected(model: ModelFeatures, k: int, seed: int) -> ModelFeatures:
    """``model`` with both gradient matrices multiplied by one :func:`gaussian_projection`; ``k = 0`` returns it."""
    if k == 0:
        return model
    matrix = gaussian_projection(model.train.shape[1], k, seed)
    return ModelFeatures(
        model.train @ matrix, model.targets @ matrix, model.train_probability, model.target_probability, model.seconds
    )


def example_weights(model: ModelFeatures, gram: GramWeighting) -> np.ndarray:
    """``W``'s diagonal: ones for TRAK, ``p (1 - p)`` for the logistic regression's curvature."""
    match gram:
        case GramWeighting.UNIFORM:
            return np.ones(len(model.train_probability))
        case GramWeighting.FISHER:
            p = model.train_probability
            return p * (1.0 - p)


def gram_matrix(features: np.ndarray, weights: np.ndarray, damping: float, relative: bool) -> np.ndarray:
    """``Phi^T diag(weights) Phi + lambda I``, with ``lambda`` scaled by the mean diagonal entry when ``relative``."""
    gram = features.T @ (weights[:, None] * features)
    scale = float(np.trace(gram)) / max(gram.shape[0], 1) if relative else 1.0
    return gram + damping * scale * np.eye(gram.shape[0])


def kernel(model: ModelFeatures, config: TrakConfig, index: int = 0) -> np.ndarray:
    """``psi_t^T (Phi^T W Phi + lambda I)^{-1} phi_i`` for one model, shape ``(T, N)``.

    ``index`` is the model's position in the ensemble; its projection uses
    seed ``config.seed + index``.
    """
    reduced = projected(model, config.projection_dim, config.seed + index)
    gram = gram_matrix(reduced.train, example_weights(reduced, config.gram), config.damping, config.relative_damping)
    return solve_symmetric(gram, reduced.targets.T).T @ reduced.train.T


def solve_symmetric(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """``matrix^{-1} rhs`` by Cholesky when ``matrix`` is positive definite, otherwise the least-squares solution."""
    try:
        factor = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    return np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))


def example_scores(models: Sequence[ModelFeatures], config: TrakConfig) -> np.ndarray:
    """``tau[t, i]`` over the first ``config.models`` models: mean kernel times mean ``q``, shape ``(T, N)``."""
    if len(models) < config.models:
        raise ValueError(f"config needs {config.models} models, got {len(models)}")
    chosen = models[: config.models]
    mean_kernel = np.mean([kernel(model, config, i) for i, model in enumerate(chosen)], axis=0)
    if not config.reweight:
        return mean_kernel
    mean_q = np.mean([1.0 - model.train_probability for model in chosen], axis=0)
    return mean_kernel * mean_q[None, :]


def unit_sums(scores: np.ndarray, rows: Sequence[np.ndarray]) -> np.ndarray:
    """Each unit's score per target, the sum over its examples' columns: shape ``(units, T)``."""
    out = np.zeros((len(rows), scores.shape[0]))
    for u, unit in enumerate(rows):
        out[u] = scores[:, np.asarray(unit, dtype=np.int64)].sum(axis=1)
    return out


def score_deltas(unit_scores: np.ndarray, target_probability: np.ndarray) -> np.ndarray:
    """Estimated change of each target's anomaly score when a unit is removed: ``p (1 - p) tau``."""
    p = np.asarray(target_probability, dtype=float)
    return unit_scores * (p * (1.0 - p))[None, :]


@dataclass(frozen=True)
class TrakEnsemble:
    """Fitted detectors that share one token embedding; the first is the detector being explained.

    ``fit_seconds`` is the time each detector's fit cost the estimate: zero
    for the explained detector, which exists anyway, and the refit time for
    every other member.
    """

    detectors: Tuple[FlashDetector, ...]
    fit_seconds: Tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.detectors or len(self.detectors) != len(self.fit_seconds):
            raise ValueError("an ensemble needs at least one detector and one fit time per detector")


def detector_features(
    detector: FlashDetector, train: GraphInputs, test: GraphInputs, target_rows: Sequence[int]
) -> ModelFeatures:
    """Margin gradients of every training node and of the target rows, with ``p[y]`` for each."""
    started = time.perf_counter()
    classifier = detector.classifier
    target_rows = np.asarray(target_rows, dtype=np.int64)
    train_grads = node_margin_gradients(classifier, train, np.arange(len(train.labels)))
    target_grads = node_margin_gradients(classifier, test, target_rows)
    train_p = label_probabilities(classifier.forward(train.features, train.structure).probabilities, train.labels)
    test_probabilities = classifier.forward(test.features, test.structure).probabilities[target_rows]
    test_p = label_probabilities(test_probabilities, test.labels[target_rows])
    return ModelFeatures(train_grads, target_grads, train_p, test_p, time.perf_counter() - started)


def ensemble_features(
    ensemble: TrakEnsemble,
    count: int,
    train: ProvenanceGraph,
    train_labels: Sequence[int],
    test: ProvenanceGraph,
    target_rows: Sequence[int],
) -> Tuple[ModelFeatures, ...]:
    """:func:`detector_features` of the ensemble's first ``count`` detectors."""
    if count > len(ensemble.detectors):
        raise ValueError(f"configs need {count} models, the ensemble has {len(ensemble.detectors)}")
    out = []
    for detector in ensemble.detectors[:count]:
        train_inputs = GraphInputs.of(detector, train, train_labels)
        test_inputs = GraphInputs.of(detector, test, test.class_labels())
        out.append(detector_features(detector, train_inputs, test_inputs, target_rows))
    return tuple(out)


def trak(
    ensemble: TrakEnsemble,
    train: ProvenanceGraph,
    train_labels: Sequence[int],
    test: ProvenanceGraph,
    targets: Sequence[str],
    units: Sequence[TrainingUnit],
    configs: Sequence[TrakConfig],
) -> Dict[str, AttributionMatrix]:
    """TRAK estimates of every unit's leave-group-out delta for every target, one matrix per config name.

    Every detector must be fitted on ``train``. Each matrix's ``baseline``
    holds the explained detector's target scores, and ``refit_seconds`` the
    time per unit: the margin gradients and fits of the models the config
    uses, plus its own kernel computation, shared evenly across units.
    """
    index = test.node_index()
    target_rows = [index[uuid] for uuid in targets]
    models = ensemble_features(ensemble, max(c.models for c in configs), train, train_labels, test, target_rows)
    rows = [unit_rows(train, unit) for unit in units]
    explained = models[0]
    ids = tuple(unit.unit_id for unit in units)
    out: Dict[str, AttributionMatrix] = {}
    for config in configs:
        started = time.perf_counter()
        deltas = score_deltas(unit_sums(example_scores(models, config), rows), explained.target_probability)
        members = range(config.models)
        spent = time.perf_counter() - started + sum(models[i].seconds + ensemble.fit_seconds[i] for i in members)
        per_unit = spent / max(len(units), 1)
        baseline = 1.0 - explained.target_probability
        out[config.name()] = AttributionMatrix(ids, tuple(targets), baseline, deltas, (per_unit,) * len(units))
    return out
