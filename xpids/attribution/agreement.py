"""Agreement between an attribution estimate and an exact reference.

Milestone M4 judges cheap attribution methods by how closely they reproduce
exact leave-group-out retraining on instances small enough to compute it.
This module compares two :class:`~xpids.attribution.loo.AttributionMatrix`
objects over the same units and targets: correlation of the units' mean
attributions (what a ranking of units uses), the mean per-target rank
correlation (what an analyst explaining one detection uses), overlap of the
top-ranked units, and agreement on the sign of each mean attribution.

Not responsible for: computing either matrix, or judging a ranking against
the planted corruption (see :mod:`xpids.attribution.quality`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Sequence

import numpy as np

from xpids.attribution.loo import Aggregate, AttributionMatrix


@dataclass(frozen=True)
class Agreement:
    """How closely an estimate's attributions follow a reference's.

    ``pearson`` and ``spearman`` correlate the units' mean attributions over
    targets; ``per_target_spearman`` is the Spearman correlation of one
    target's column, averaged over targets with non-constant columns;
    ``top_k_overlap`` is the fraction of the reference's ``k`` highest units
    that the estimate also ranks in its top ``k``; ``sign_agreement`` is the
    fraction of units whose mean attributions have the same sign (zero counts
    as its own sign). Correlations are ``nan`` when either side is constant.
    """

    units: int
    k: int
    pearson: float
    spearman: float
    per_target_spearman: float
    top_k_overlap: float
    sign_agreement: float

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return asdict(self)


def average_ranks(values: Sequence[float]) -> np.ndarray:
    """1-based ranks of ``values`` in ascending order, ties sharing their average rank."""
    array = np.asarray(values, dtype=float)
    order = np.argsort(array, kind="stable")
    ranks = np.empty(len(array))
    start = 0
    while start < len(array):
        end = start
        while end + 1 < len(array) and array[order[end + 1]] == array[order[start]]:
            end += 1
        ranks[order[start : end + 1]] = (start + end) / 2.0 + 1.0
        start = end + 1
    return ranks


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    """Pearson correlation, ``nan`` when either input is constant or shorter than 2."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation (Pearson correlation of average ranks)."""
    return pearson(average_ranks(a), average_ranks(b))


def top_k(values: np.ndarray, k: int) -> set:
    """Indices of the ``k`` largest values, ties broken by position."""
    return set(sorted(range(len(values)), key=lambda i: (-values[i], i))[:k])


def agreement(estimate: AttributionMatrix, reference: AttributionMatrix, k: int = 5) -> Agreement:
    """Agreement of ``estimate`` with ``reference`` over their shared units and targets."""
    if estimate.units != reference.units or estimate.targets != reference.targets:
        raise ValueError("estimate and reference must list the same units and targets in the same order")
    est = np.array(list(estimate.unit_scores(Aggregate.MEAN).values()))
    ref = np.array(list(reference.unit_scores(Aggregate.MEAN).values()))
    k = min(k, len(est))
    columns = [spearman(estimate.deltas[:, j], reference.deltas[:, j]) for j in range(len(estimate.targets))]
    finite = [c for c in columns if not math.isnan(c)]
    return Agreement(
        units=len(est),
        k=k,
        pearson=pearson(est, ref),
        spearman=spearman(est, ref),
        per_target_spearman=float(np.mean(finite)) if finite else math.nan,
        top_k_overlap=len(top_k(est, k) & top_k(ref, k)) / k if k else math.nan,
        sign_agreement=float(np.mean(np.sign(est) == np.sign(ref))) if len(est) else math.nan,
    )
