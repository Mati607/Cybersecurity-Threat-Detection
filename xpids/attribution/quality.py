"""Judging training-unit rankings against the benchmark's planted corruption.

The synthetic benchmark records exactly which training processes are attack
activity inside the supposedly benign window (contamination) and which are
benign-labelled imitations of an attack (poisoning). A useful attribution
method should rank the units holding those processes above clean units when
it explains why planted test attacks were scored as normal. This module
scores any ranking of units against that ground truth, and provides the
non-attribution baseline that a method has to beat: ranking training
processes by how anomalous the detector finds them when they are held out
(the out-of-fold scores of :func:`xpids.evaluation.out_of_fold_scores`).

Not responsible for: computing attributions (see :mod:`xpids.attribution.loo`).
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Dict, Sequence, Set

from xpids.attribution.units import TrainingUnit
from xpids.evaluation import average_precision, roc_auc


@dataclass(frozen=True)
class RankingQuality:
    """How well a unit ranking puts the positive units first.

    ``precision_at_k`` uses ``k`` equal to the number of positives, so it
    equals R-precision; ``prevalence`` is the average precision a random
    ranking has in expectation. ``best_positive_rank`` is the 1-based rank of
    the highest-ranked positive (ties broken by unit order), the number of
    units an analyst inspects before reaching the first corrupted one.
    """

    units: int
    positives: int
    roc_auc: float
    average_precision: float
    precision_at_k: float
    prevalence: float
    best_positive_rank: int

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return asdict(self)


def ranking_quality(scores: Dict[str, float], positives: Set[str], order: Sequence[str]) -> RankingQuality:
    """Quality of ranking the units in ``order`` by ``scores`` (higher first) for ``positives``.

    Units with no positive or no negative give ROC AUC ``nan``, as in
    :func:`xpids.evaluation.roc_auc`.
    """
    if set(scores) != set(order):
        raise ValueError("scores and order must cover the same units")
    labels = [1 if unit in positives else 0 for unit in order]
    values = [scores[unit] for unit in order]
    ranked = sorted(range(len(order)), key=lambda i: (-values[i], i))
    k = sum(labels)
    hits = sum(labels[i] for i in ranked[:k])
    ranks = [position + 1 for position, i in enumerate(ranked) if labels[i]]
    return RankingQuality(
        units=len(order),
        positives=k,
        roc_auc=roc_auc(values, labels),
        average_precision=average_precision(values, labels) if k else math.nan,
        precision_at_k=hits / k if k else math.nan,
        prevalence=k / len(order) if order else math.nan,
        best_positive_rank=min(ranks) if ranks else 0,
    )


def units_from_process_scores(units: Sequence[TrainingUnit], process_scores: Dict[str, float]) -> Dict[str, float]:
    """Score each unit by the largest score of its processes (processes without a score count as ``-inf``)."""
    return {unit.unit_id: max(process_scores.get(p, -math.inf) for p in sorted(unit.processes)) for unit in units}


def random_scores(units: Sequence[TrainingUnit], seed: int) -> Dict[str, float]:
    """A seeded random ranking, the chance-level reference."""
    rng = random.Random(seed)
    return {unit.unit_id: rng.random() for unit in units}
