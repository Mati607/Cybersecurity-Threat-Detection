"""Removal-and-retrain curves.

An attribution ranks training units by how much their removal would raise
the malicious targets' scores. The direct test of that ranking is to remove
its ``k`` highest units together, retrain, and measure how far the targets'
mean score actually moves, for growing ``k``. A ranking that points at the
training data that masks the attacks produces a curve that rises quickly; a
random ranking does not. The curve also gives the additive prediction for
each removal, the sum of the removed units' deltas, so that the departure
from additivity at large ``k`` is visible next to it.

The curve is a fidelity measure for the attribution targets themselves: the
units are chosen with the targets' scores, so the curve says nothing about
detection on data the ranking did not see. Cleaning a training window and
measuring detection on held-out attacks is milestone M6.

Not responsible for: producing the ranking (any unit score dictionary will
do) or the subset designs of the linear datamodeling score (see
:mod:`xpids.attribution.datamodels`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from xpids.attribution.datamodels import SeededFactory, remove_units
from xpids.attribution.loo import AttributionMatrix, LabelLookup, fit_and_score
from xpids.attribution.units import TrainingUnit
from xpids.graph import ProvenanceGraph


def ranked_units(scores: Mapping[str, float], units: Sequence[TrainingUnit]) -> List[str]:
    """Unit IDs by descending score, ties broken by the order of ``units``."""
    order = {u.unit_id: i for i, u in enumerate(units)}
    return sorted(order, key=lambda u: (-scores[u], order[u]))


def planted_first(positives: set, units: Sequence[TrainingUnit], seed: int) -> List[str]:
    """Ranking that lists the units in ``positives`` first and the rest after them, each part in seeded random order.

    The reference curve: what removing the planted corruption first does.
    """
    rng = np.random.default_rng(seed)
    ids = [u.unit_id for u in units]
    first = [ids[i] for i in rng.permutation(len(ids)) if ids[i] in positives]
    rest = [ids[i] for i in rng.permutation(len(ids)) if ids[i] not in positives]
    return first + rest


@dataclass(frozen=True)
class RemovalCurve:
    """Mean target score shift after removing a ranking's top units and retraining.

    ``shifts[i]`` is the seed-averaged change of the targets' mean score when
    the top ``ks[i]`` units are removed, relative to training on every unit
    with the same seeds; ``seed_shifts[k, i]`` holds the per-seed values;
    ``predicted[i]`` is the additive prediction from ``matrix`` when one was
    given (``nan`` otherwise); ``removed`` lists the ranking's top
    ``max(ks)`` units.
    """

    ks: Tuple[int, ...]
    shifts: np.ndarray
    seed_shifts: np.ndarray
    predicted: np.ndarray
    removed: Tuple[str, ...]
    seconds: float

    def area(self) -> float:
        """Mean shift over the curve's points, a one-number summary that weights every ``k`` equally."""
        return float(np.mean(self.shifts)) if len(self.shifts) else float("nan")

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return {
            "ks": list(self.ks),
            "shifts": self.shifts.tolist(),
            "seed_shifts": self.seed_shifts.tolist(),
            "predicted": self.predicted.tolist(),
            "removed": list(self.removed),
            "area": self.area(),
            "seconds": self.seconds,
        }


def predicted_shift(matrix: AttributionMatrix, removed: Sequence[str]) -> float:
    """Additive prediction of the targets' mean score shift when ``removed`` are left out together."""
    rows = [matrix.units.index(u) for u in removed]
    return float(matrix.deltas[rows].sum(axis=0).mean()) if rows and matrix.targets else 0.0


def full_scores(
    seeded_factory: SeededFactory,
    seeds: Sequence[int],
    train: ProvenanceGraph,
    labels: LabelLookup,
    test: ProvenanceGraph,
    targets: Sequence[str],
) -> np.ndarray:
    """Targets' mean score after training on every unit, one value per seed."""
    return np.array([fit_and_score(seeded_factory(s), train, labels, test, targets).mean() for s in seeds])


def removal_curve(
    seeded_factory: SeededFactory,
    seeds: Sequence[int],
    train: ProvenanceGraph,
    labels: LabelLookup,
    test: ProvenanceGraph,
    targets: Sequence[str],
    units: Sequence[TrainingUnit],
    ranking: Sequence[str],
    ks: Sequence[int],
    full: np.ndarray,
    matrix: Optional[AttributionMatrix] = None,
) -> RemovalCurve:
    """Remove the top ``k`` units of ``ranking`` for every ``k`` in ``ks``, retrain with every seed, and record the shift.

    ``full`` holds :func:`full_scores` for the same seeds, so every point is
    compared with a fit that shares its seed.
    """
    if any(k < 1 or k > len(ranking) for k in ks):
        raise ValueError("every k must lie between 1 and the number of ranked units")
    if len(full) != len(seeds):
        raise ValueError("full must hold one score per seed")
    by_id = {u.unit_id: u for u in units}
    started = time.perf_counter()
    per_seed = np.zeros((len(seeds), len(ks)))
    for i, k in enumerate(ks):
        reduced = remove_units(train, [by_id[u] for u in ranking[:k]])
        for s, seed in enumerate(seeds):
            per_seed[s, i] = fit_and_score(seeded_factory(seed), reduced, labels, test, targets).mean() - full[s]
    predicted = np.array([predicted_shift(matrix, ranking[:k]) if matrix else np.nan for k in ks])
    return RemovalCurve(
        tuple(ks), per_seed.mean(axis=0), per_seed, predicted, tuple(ranking[: max(ks)]), time.perf_counter() - started
    )
