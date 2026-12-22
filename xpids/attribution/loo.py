"""Leave-group-out retraining attribution.

Port of the leave-one-out loop of
``system/Training_data_attribution_methods/E3_Cadets_attri.ipynb`` (the
other ``*_attri.ipynb`` notebooks repeat it per dataset). The notebook

1. trains the detector on the full training window (its first target,
   ``"zeroth"``, matches no executable, so nothing is removed);
2. for every executable, retrains on the window without that executable's
   events and scores the test window;
3. for every malicious test process, takes the difference between the score
   with the executable removed and the full-data score, and ranks
   executables by that difference (largest increase first).

Here the removal unit is any :class:`~xpids.attribution.units.TrainingUnit`,
so the same loop attributes to executables, single processes or process
trees, and the score is the detector's anomaly score (higher is more
anomalous) rather than the notebook's prediction-confidence margin. The
attribution of unit ``u`` to target ``t`` is therefore

    ``delta[u, t] = score_{train without u}(t) - score_{train}(t)``.

A positive value means that ``u``'s presence in training lowered ``t``'s
anomaly score: ``u`` taught the detector that ``t`` looks normal. For a
malicious target that is the signature of training data that masks an
attack, which is what contamination and poisoning do.

Every refit uses the same detector factory, so learned detectors keep the
same seed; differences between refits still include optimisation noise,
which :func:`retraining_noise` measures.

Not responsible for: choosing units (see :mod:`xpids.attribution.units`) or
judging attributions against ground truth (see
:mod:`xpids.attribution.quality`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from xpids.attribution.units import TrainingUnit, remove_unit
from xpids.detectors.base import NodeDetector
from xpids.graph import ProvenanceGraph

DetectorFactory = Callable[[], NodeDetector]
LabelLookup = Callable[[ProvenanceGraph], List[int]]


class Aggregate(Enum):
    """How a unit's attributions to several targets are combined into one score."""

    MEAN = "mean"
    MAX = "max"
    SUM_POSITIVE = "sum_positive"


@dataclass(frozen=True)
class AttributionMatrix:
    """Leave-group-out attributions of training units to test targets.

    ``deltas[i, j]`` is the change in target ``targets[j]``'s score when unit
    ``units[i]`` is removed from training; ``baseline`` holds the full-data
    scores of the targets. ``refit_seconds`` records the wall time of each
    unit's refit and rescoring, in unit order.
    """

    units: Tuple[str, ...]
    targets: Tuple[str, ...]
    baseline: np.ndarray
    deltas: np.ndarray
    refit_seconds: Tuple[float, ...] = field(default=())

    def __post_init__(self) -> None:
        if self.deltas.shape != (len(self.units), len(self.targets)):
            raise ValueError(f"deltas shape {self.deltas.shape} does not match units and targets")
        if self.baseline.shape != (len(self.targets),):
            raise ValueError("baseline must have one score per target")

    def unit_scores(self, aggregate: Aggregate = Aggregate.MEAN) -> Dict[str, float]:
        """One score per unit, combining its deltas over all targets."""
        if not self.targets:
            return {unit: 0.0 for unit in self.units}
        match aggregate:
            case Aggregate.MEAN:
                values = self.deltas.mean(axis=1)
            case Aggregate.MAX:
                values = self.deltas.max(axis=1)
            case Aggregate.SUM_POSITIVE:
                values = np.clip(self.deltas, 0.0, None).sum(axis=1)
        return dict(zip(self.units, values.tolist()))

    def for_targets(self, targets: Sequence[str]) -> "AttributionMatrix":
        """The same attributions restricted to ``targets``, in the given order."""
        columns = [self.targets.index(t) for t in targets]
        return AttributionMatrix(
            self.units, tuple(targets), self.baseline[columns], self.deltas[:, columns], self.refit_seconds
        )

    def top_units(self, target: str, k: int) -> List[Tuple[str, float]]:
        """The ``k`` units whose removal raises ``target``'s score most, as in the notebooks' top-k.

        Ties are broken by unit order so the result is deterministic.
        """
        column = self.deltas[:, self.targets.index(target)]
        order = sorted(range(len(self.units)), key=lambda i: (-column[i], i))
        return [(self.units[i], float(column[i])) for i in order[:k]]

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return {
            "units": list(self.units),
            "targets": list(self.targets),
            "baseline": self.baseline.tolist(),
            "deltas": self.deltas.tolist(),
            "refit_seconds": list(self.refit_seconds),
        }


def labels_from(observed: Dict[str, int]) -> LabelLookup:
    """Label lookup that reads each node's observed (possibly noisy) training label."""
    return lambda graph: [observed[uuid] for uuid in graph.node_order()]


def fit_and_score(
    factory: DetectorFactory, train: ProvenanceGraph, labels: LabelLookup, test: ProvenanceGraph, targets: Sequence[str]
) -> np.ndarray:
    """Fit a fresh detector on ``train`` and return its scores of ``targets`` in ``test``."""
    scores = factory().fit(train, labels(train)).score_by_node(test)
    return np.array([scores[uuid] for uuid in targets], dtype=float)


def leave_group_out(
    factory: DetectorFactory,
    train: ProvenanceGraph,
    labels: LabelLookup,
    test: ProvenanceGraph,
    targets: Sequence[str],
    units: Sequence[TrainingUnit],
) -> AttributionMatrix:
    """Exact retraining attribution of every unit in ``units`` to every target.

    Runs ``len(units) + 1`` fits: one on the full ``train`` graph and one
    without each unit. Targets are node UUIDs of ``test``.
    """
    missing = [uuid for uuid in targets if uuid not in test.nodes]
    if missing:
        raise KeyError(f"targets not in the test graph: {missing[:3]}")
    baseline = fit_and_score(factory, train, labels, test, targets)
    deltas = np.zeros((len(units), len(targets)))
    seconds = []
    for row, unit in enumerate(units):
        started = time.perf_counter()
        reduced = remove_unit(train, unit)
        deltas[row] = fit_and_score(factory, reduced, labels, test, targets) - baseline
        seconds.append(time.perf_counter() - started)
    return AttributionMatrix(tuple(u.unit_id for u in units), tuple(targets), baseline, deltas, tuple(seconds))


@dataclass(frozen=True)
class RetrainingNoise:
    """Spread of target scores across refits on the same data with different seeds.

    ``per_target_std`` is the sample standard deviation of each target's
    score over the seeds; ``mean_score_std`` is the standard deviation of the
    mean target score, the quantity that :attr:`Aggregate.MEAN` attributions
    are differences of.
    """

    seeds: Tuple[int, ...]
    per_target_std: np.ndarray
    mean_score_std: float

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return {
            "seeds": list(self.seeds),
            "per_target_std_mean": float(self.per_target_std.mean()) if self.per_target_std.size else 0.0,
            "mean_score_std": self.mean_score_std,
        }


def retraining_noise(
    seeded_factory: Callable[[int], DetectorFactory],
    train: ProvenanceGraph,
    labels: LabelLookup,
    test: ProvenanceGraph,
    targets: Sequence[str],
    seeds: Sequence[int],
) -> RetrainingNoise:
    """How much target scores move when only the training seed changes.

    A leave-group-out delta smaller than this spread cannot be told apart
    from what a different seed alone would do. Deterministic detectors give
    zero spread.
    """
    if len(seeds) < 2:
        raise ValueError("need at least two seeds to estimate a spread")
    scores = np.stack([fit_and_score(seeded_factory(s), train, labels, test, targets) for s in seeds])
    per_target = scores.std(axis=0, ddof=1) if targets else np.zeros(0)
    means = scores.mean(axis=1) if targets else np.zeros(len(seeds))
    return RetrainingNoise(tuple(seeds), per_target, float(np.std(means, ddof=1)))


def fraction_above(values: Sequence[float], threshold: float) -> float:
    """Fraction of ``values`` whose absolute value exceeds ``threshold``."""
    if not len(values):
        return 0.0
    return float(np.mean(np.abs(np.asarray(values, dtype=float)) > threshold))


@dataclass(frozen=True)
class SeedAveragedAttribution:
    """Leave-group-out attributions repeated with several training seeds.

    Every seed refits the full window and every reduced window with that
    seed, so each per-seed delta compares two fits that share their
    optimisation randomness; averaging over seeds removes the part of a
    delta that depends on the particular seed. ``mean`` holds the averaged
    deltas and baselines.
    """

    seeds: Tuple[int, ...]
    per_seed: Tuple[AttributionMatrix, ...]
    mean: AttributionMatrix

    def unit_standard_errors(self, aggregate: Aggregate = Aggregate.MEAN) -> Dict[str, float]:
        """Standard error over seeds of each unit's aggregated score."""
        values = np.array([list(m.unit_scores(aggregate).values()) for m in self.per_seed])
        errors = values.std(axis=0, ddof=1) / np.sqrt(len(self.seeds))
        return dict(zip(self.mean.units, errors.tolist()))

    def fraction_resolved(self, multiplier: float = 2.0, aggregate: Aggregate = Aggregate.MEAN) -> float:
        """Fraction of units whose seed-averaged score exceeds ``multiplier`` standard errors in magnitude."""
        scores = self.mean.unit_scores(aggregate)
        errors = self.unit_standard_errors(aggregate)
        if not scores:
            return 0.0
        return float(np.mean([abs(scores[u]) > multiplier * errors[u] for u in self.mean.units]))


def seed_averaged_leave_group_out(
    seeded_factory: Callable[[int], DetectorFactory],
    seeds: Sequence[int],
    train: ProvenanceGraph,
    labels: LabelLookup,
    test: ProvenanceGraph,
    targets: Sequence[str],
    units: Sequence[TrainingUnit],
) -> SeedAveragedAttribution:
    """:func:`leave_group_out` once per seed, and the average of the per-seed deltas."""
    if len(seeds) < 2:
        raise ValueError("need at least two seeds to average")
    runs = tuple(leave_group_out(seeded_factory(s), train, labels, test, targets, units) for s in seeds)
    seconds = tuple(float(v) for v in np.sum([r.refit_seconds for r in runs], axis=0))
    mean = AttributionMatrix(
        runs[0].units,
        runs[0].targets,
        np.mean([r.baseline for r in runs], axis=0),
        np.mean([r.deltas for r in runs], axis=0),
        seconds,
    )
    return SeedAveragedAttribution(tuple(seeds), runs, mean)
