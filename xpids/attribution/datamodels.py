"""Subset retraining: the linear datamodeling score and linear datamodels.

Milestone M4 has so far judged attribution estimates by how closely they
reproduce leave-group-out retraining, one unit at a time. An attribution is
also a claim about larger removals: if ``delta[u, t]`` is the change in
target ``t``'s score when unit ``u`` is removed, the additive prediction for
training on a subset ``S`` of the units is

    ``f_hat(S, t) = baseline(t) + sum_{u not in S} delta[u, t]``.

The linear datamodeling score (LDS) of Park et al. (TRAK, arXiv 2303.14186)
measures that claim: draw random subsets that keep a fixed fraction of the
units, retrain on each, and take the Spearman correlation over subsets
between the retrained score ``f(S, t)`` and ``f_hat(S, t)``, averaged over
targets. Rank correlation over subsets ignores ``baseline`` and any common
scale, so an estimate is rewarded only for ordering subsets correctly.

A linear datamodel (Ilyas et al., arXiv 2202.00622) fits the additive model
directly: ridge regression of the retrained scores on the subsets' inclusion
masks. Its coefficients are an attribution estimate whose cost is the
subset retraining itself; here it is fitted on one set of subsets and
evaluated on another.

Retraining is noisy. Every subset is refitted with several seeds, and
:meth:`SubsetOutputs.seed_lds` measures how well one seed's scores order the
subsets the way another seed's do, which bounds what any deterministic
estimate can reach against a single seed.

Not responsible for: computing the attribution estimates (see the other
modules of :mod:`xpids.attribution`) or choosing which units to remove first
(see :mod:`xpids.attribution.removal`).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from xpids.attribution.agreement import spearman
from xpids.attribution.loo import AttributionMatrix, DetectorFactory, LabelLookup, fit_and_score
from xpids.attribution.units import TrainingUnit, UnitKind, remove_unit
from xpids.graph import ProvenanceGraph

SeededFactory = Callable[[int], DetectorFactory]


@dataclass(frozen=True)
class SubsetDesign:
    """Random training subsets over a fixed list of units.

    ``masks[s, i]`` is true when subset ``s`` keeps unit ``units[i]``. Every
    subset keeps exactly ``kept`` units.
    """

    units: Tuple[str, ...]
    masks: np.ndarray
    fraction: float
    seed: int

    def __post_init__(self) -> None:
        if self.masks.ndim != 2 or self.masks.shape[1] != len(self.units):
            raise ValueError(f"masks shape {self.masks.shape} does not match {len(self.units)} units")

    @property
    def kept(self) -> int:
        """Number of units every subset keeps."""
        return int(self.masks[0].sum()) if len(self.masks) else 0

    def __len__(self) -> int:
        return len(self.masks)

    def rows(self, indices: Sequence[int]) -> "SubsetDesign":
        """The design restricted to the subsets at ``indices``, in that order."""
        return SubsetDesign(self.units, self.masks[list(indices)], self.fraction, self.seed)

    def removed(self, subset: int) -> List[int]:
        """Indices of the units subset ``subset`` leaves out."""
        return np.flatnonzero(~self.masks[subset]).tolist()


def kept_count(units: int, fraction: float) -> int:
    """Units a subset keeps: ``fraction`` of ``units``, rounded half up, at least 1 and at most ``units - 1``."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must lie strictly between 0 and 1")
    if units < 2:
        raise ValueError("need at least two units to form proper subsets")
    return min(max(int(math.floor(fraction * units + 0.5)), 1), units - 1)


def sample_subsets(units: Sequence[str], fraction: float, count: int, seed: int) -> SubsetDesign:
    """``count`` subsets drawn uniformly among those that keep :func:`kept_count` of ``units``."""
    if count < 1:
        raise ValueError("count must be positive")
    kept = kept_count(len(units), fraction)
    rng = np.random.default_rng(seed)
    masks = np.zeros((count, len(units)), dtype=bool)
    for row in range(count):
        masks[row, rng.choice(len(units), size=kept, replace=False)] = True
    return SubsetDesign(tuple(units), masks, fraction, seed)


def remove_units(graph: ProvenanceGraph, units: Sequence[TrainingUnit]) -> ProvenanceGraph:
    """Training graph without every unit in ``units``.

    Process and process-tree units are removed in one pass over the events;
    executable units, which remove by name, are removed one after another.
    """
    by_name = [u for u in units if u.kind is UnitKind.EXECUTABLE]
    actors = set().union(*(u.processes for u in units if u.kind is not UnitKind.EXECUTABLE))
    reduced = graph.without_actors(actors) if actors else graph
    for unit in by_name:
        reduced = remove_unit(reduced, unit)
    return reduced


@dataclass(frozen=True)
class LinearDatamodelingScore:
    """Rank agreement over subsets between predicted and retrained scores.

    ``mean`` averages the per-target Spearman correlations over targets with
    non-constant scores (``nan`` if none); ``aggregate`` is the Spearman
    correlation of the mean score over targets, the quantity that
    :attr:`~xpids.attribution.loo.Aggregate.MEAN` unit scores rank by;
    ``finite_targets`` counts the targets in ``mean``.
    """

    subsets: int
    targets: int
    finite_targets: int
    mean: float
    aggregate: float

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return {
            "subsets": self.subsets,
            "targets": self.targets,
            "finite_targets": self.finite_targets,
            "mean": self.mean,
            "aggregate": self.aggregate,
        }

    @staticmethod
    def average(scores: Sequence["LinearDatamodelingScore"]) -> "LinearDatamodelingScore":
        """Field-wise mean of several scores over the same subsets, ignoring ``nan``."""
        means = [s.mean for s in scores if not math.isnan(s.mean)]
        aggregates = [s.aggregate for s in scores if not math.isnan(s.aggregate)]
        return LinearDatamodelingScore(
            subsets=scores[0].subsets,
            targets=scores[0].targets,
            finite_targets=min(s.finite_targets for s in scores),
            mean=float(np.mean(means)) if means else math.nan,
            aggregate=float(np.mean(aggregates)) if aggregates else math.nan,
        )


def linear_datamodeling_score(predicted: np.ndarray, actual: np.ndarray) -> LinearDatamodelingScore:
    """LDS of ``predicted`` against ``actual``, both of shape ``(subsets, targets)``."""
    if predicted.shape != actual.shape or predicted.ndim != 2:
        raise ValueError("predicted and actual must be matrices of the same shape")
    columns = [spearman(predicted[:, j], actual[:, j]) for j in range(actual.shape[1])]
    finite = [c for c in columns if not math.isnan(c)]
    aggregate = spearman(predicted.mean(axis=1), actual.mean(axis=1)) if actual.shape[1] else math.nan
    return LinearDatamodelingScore(
        subsets=actual.shape[0],
        targets=actual.shape[1],
        finite_targets=len(finite),
        mean=float(np.mean(finite)) if finite else math.nan,
        aggregate=aggregate,
    )


@dataclass(frozen=True)
class SubsetOutputs:
    """Retrained target scores on every subset of a design, for several seeds.

    ``scores[k, s, j]`` is target ``targets[j]``'s score after training with
    seed ``seeds[k]`` on subset ``s``; ``seconds`` is the wall time of all
    refits.
    """

    design: SubsetDesign
    targets: Tuple[str, ...]
    seeds: Tuple[int, ...]
    scores: np.ndarray
    seconds: float

    def __post_init__(self) -> None:
        expected = (len(self.seeds), len(self.design), len(self.targets))
        if self.scores.shape != expected:
            raise ValueError(f"scores shape {self.scores.shape} does not match {expected}")

    def mean(self) -> np.ndarray:
        """Seed-averaged scores, one row per subset."""
        return self.scores.mean(axis=0)

    def rows(self, indices: Sequence[int]) -> "SubsetOutputs":
        """The outputs of the subsets at ``indices``, in that order."""
        index = list(indices)
        return SubsetOutputs(self.design.rows(index), self.targets, self.seeds, self.scores[:, index], self.seconds)

    def seed_lds(self) -> "LinearDatamodelingScore":
        """LDS of one seed's scores as a prediction of another seed's, averaged over ordered seed pairs."""
        if len(self.seeds) < 2:
            raise ValueError("need at least two seeds")
        pairs = [(a, b) for a in range(len(self.seeds)) for b in range(len(self.seeds)) if a != b]
        scores = [linear_datamodeling_score(self.scores[a], self.scores[b]) for a, b in pairs]
        return LinearDatamodelingScore.average(scores)


def subset_outputs(
    seeded_factory: SeededFactory,
    seeds: Sequence[int],
    train: ProvenanceGraph,
    labels: LabelLookup,
    test: ProvenanceGraph,
    targets: Sequence[str],
    units: Sequence[TrainingUnit],
    design: SubsetDesign,
) -> SubsetOutputs:
    """Refit on every subset of ``design`` with every seed and score ``targets``.

    ``units`` must list the design's units in the same order.
    """
    if tuple(u.unit_id for u in units) != design.units:
        raise ValueError("units do not match the design's units")
    started = time.perf_counter()
    scores = np.zeros((len(seeds), len(design), len(targets)))
    for row in range(len(design)):
        reduced = remove_units(train, [units[i] for i in design.removed(row)])
        for k, seed in enumerate(seeds):
            scores[k, row] = fit_and_score(seeded_factory(seed), reduced, labels, test, targets)
    return SubsetOutputs(design, tuple(targets), tuple(seeds), scores, time.perf_counter() - started)


def additive_predictions(matrix: AttributionMatrix, design: SubsetDesign) -> np.ndarray:
    """``baseline + sum of the removed units' deltas`` for every subset and target."""
    if matrix.units != design.units:
        raise ValueError("matrix and design must list the same units in the same order")
    removed = (~design.masks).astype(float)
    return matrix.baseline[None, :] + removed @ matrix.deltas


def matrix_lds(matrix: AttributionMatrix, outputs: SubsetOutputs) -> LinearDatamodelingScore:
    """LDS of ``matrix``'s additive predictions against the seed-averaged retrained scores."""
    if matrix.targets != outputs.targets:
        raise ValueError("matrix and outputs must list the same targets in the same order")
    return linear_datamodeling_score(additive_predictions(matrix, outputs.design), outputs.mean())


@dataclass(frozen=True)
class RidgeFit:
    """A ridge regression of every target's score on the inclusion masks.

    ``weights[i, j]`` is unit ``i``'s coefficient for target ``j``,
    ``intercepts[j]`` the intercept, and ``ridge[j]`` the penalty chosen for
    target ``j`` by exact leave-one-out error on the fitting subsets.
    """

    weights: np.ndarray
    intercepts: np.ndarray
    ridge: np.ndarray


def ridge_leave_one_out(masks: np.ndarray, y: np.ndarray, ridge: float) -> Tuple[np.ndarray, float, float]:
    """Ridge fit with an unpenalised intercept and its exact leave-one-out mean squared error.

    Returns ``(weights, intercept, loo_mse)``. Columns are centred so the
    intercept is the mean of ``y``; the leave-one-out residuals use the
    diagonal of the hat matrix of the centred problem plus ``1/n`` for the
    intercept.
    """
    x = masks.astype(float)
    n = len(x)
    centred = x - x.mean(axis=0)
    gram = centred.T @ centred + ridge * np.eye(x.shape[1])
    inverse = np.linalg.pinv(gram)
    weights = inverse @ centred.T @ (y - y.mean())
    intercept = float(y.mean() - x.mean(axis=0) @ weights)
    hat = np.einsum("ij,jk,ik->i", centred, inverse, centred) + 1.0 / n
    residuals = (y - (x @ weights + intercept)) / np.clip(1.0 - hat, 1e-12, None)
    return weights, intercept, float(np.mean(residuals**2))


def fit_ridge(masks: np.ndarray, outputs: np.ndarray, ridges: Sequence[float]) -> RidgeFit:
    """For every target, the ridge fit whose penalty in ``ridges`` has the lowest leave-one-out error."""
    if not ridges:
        raise ValueError("need at least one ridge penalty")
    weights = np.zeros((masks.shape[1], outputs.shape[1]))
    intercepts = np.zeros(outputs.shape[1])
    chosen = np.zeros(outputs.shape[1])
    for j in range(outputs.shape[1]):
        fits = [(ridge_leave_one_out(masks, outputs[:, j], r), r) for r in ridges]
        (w, b, _), r = min(fits, key=lambda item: item[0][2])
        weights[:, j], intercepts[j], chosen[j] = w, b, r
    return RidgeFit(weights, intercepts, chosen)


def datamodel_matrix(
    fit: RidgeFit, units: Tuple[str, ...], targets: Tuple[str, ...], seconds: float
) -> AttributionMatrix:
    """A linear datamodel as an attribution matrix: removing ``u`` changes ``t`` by ``-weights[u, t]``.

    ``baseline`` is the datamodel's prediction for the full training set;
    ``seconds`` (the cost of the subset refits and the fit) is spread evenly
    over the units.
    """
    baseline = fit.intercepts + fit.weights.sum(axis=0)
    per_unit = seconds / max(len(units), 1)
    return AttributionMatrix(units, targets, baseline, -fit.weights, (per_unit,) * len(units))


def linear_datamodel(outputs: SubsetOutputs, ridges: Sequence[float]) -> Tuple[AttributionMatrix, RidgeFit]:
    """Fit a linear datamodel to the seed-averaged scores of ``outputs`` and return it as an attribution."""
    started = time.perf_counter()
    fit = fit_ridge(outputs.design.masks, outputs.mean(), ridges)
    seconds = outputs.seconds + time.perf_counter() - started
    return datamodel_matrix(fit, outputs.design.units, outputs.targets, seconds), fit
