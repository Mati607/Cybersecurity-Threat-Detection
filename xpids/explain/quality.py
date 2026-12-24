"""Quality of event-level explanations.

Two different questions are kept apart:

* *Plausibility*: do the highest-scored events coincide with the steps of the
  planted attack? This needs the benchmark's ground truth and says whether an
  analyst would be shown the attack.
* *Fidelity*: do those events drive the detector's score? This needs only the
  detector. *Necessity* (fidelity+) is the fall in the anomaly score when the
  top ``k`` events are removed, and *sufficiency gap* (fidelity-) the fall
  when only they are kept (see Yuan et al., 2020, for both). Both use true
  removal, with features recomputed.

A faithful explanation of a detector that relies on something other than the
attack is not plausible, so neither measure stands in for the other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import AbstractSet, Dict, FrozenSet, Sequence, Set, Tuple

import numpy as np

from xpids.evaluation import average_precision, roc_auc
from xpids.explain.local_model import LocalEventModel
from xpids.explain.scope import EventScope
from xpids.graph import ProvenanceGraph


def top_events(scores: Sequence[float], k: int, rng: np.random.Generator) -> FrozenSet[int]:
    """Columns of the ``k`` highest scores; ties are broken at random, not by event order."""
    if k < 0:
        raise ValueError("k must be non-negative")
    order = np.lexsort((rng.random(len(scores)), -np.asarray(scores, dtype=float)))
    return frozenset(order[:k].tolist())


@dataclass(frozen=True)
class StepRecovery:
    """How well scores rank attack-step events above the other events of a scope.

    ``average_precision`` and ``roc_auc`` are NaN when the scope holds only
    attack steps or none; ``prevalence`` is the fraction of attack steps, the
    value a random ranking's precision has on average.
    """

    average_precision: float
    roc_auc: float
    prevalence: float

    @classmethod
    def of(cls, scores: Sequence[float], steps: Sequence[bool]) -> "StepRecovery":
        """Compare ``scores`` with the per-event ground truth ``steps``."""
        labels = [int(s) for s in steps]
        prevalence = sum(labels) / len(labels)
        if prevalence in (0.0, 1.0):
            return cls(math.nan, math.nan, prevalence)
        values = [float(s) for s in scores]
        return cls(average_precision(values, labels), roc_auc(values, labels), prevalence)


@dataclass(frozen=True)
class Fidelity:
    """Fall in the anomaly score without the top ``k`` events, and with only them."""

    k: int
    necessity: float
    sufficiency_gap: float


def fidelity(model: LocalEventModel, scores: Sequence[float], sizes: Sequence[int], rng: np.random.Generator
             ) -> Dict[int, Fidelity]:
    """:class:`Fidelity` at every explanation size; sizes beyond the scope select all of it."""
    everything = frozenset(range(model.events))
    tops = [top_events(scores, k, rng) for k in sizes]
    kept = [everything, *(everything - top for top in tops), *tops]
    values = model.scores_without_masking(kept)
    full, without, only = values[0], values[1 : 1 + len(tops)], values[1 + len(tops) :]
    return {
        k: Fidelity(k, float(full - removed), float(full - alone)) for k, removed, alone in zip(sizes, without, only)
    }


def jaccard(first: AbstractSet[int], second: AbstractSet[int]) -> float:
    """Overlap of two event sets (1 when both are empty)."""
    union = first | second
    return len(first & second) / len(union) if union else 1.0


def mean_pairwise_jaccard(sets: Sequence[AbstractSet[int]]) -> float:
    """Mean overlap over all pairs of ``sets``; NaN with fewer than two."""
    pairs = [jaccard(a, b) for i, a in enumerate(sets) for b in sets[i + 1 :]]
    return sum(pairs) / len(pairs) if pairs else math.nan


@dataclass(frozen=True)
class MessageCoverage:
    """How many of a target's own attack steps an edge mask can represent at all.

    ``own_steps`` counts the attack steps with the target as an endpoint and
    ``as_messages`` those among them that deliver a message to the target or
    to one of its direct in-neighbours. No edge-masking explainer can give a
    non-zero score to the others.
    """

    own_steps: int
    as_messages: int

    @classmethod
    def of(cls, graph: ProvenanceGraph, scope: EventScope, steps: Set[int]) -> "MessageCoverage":
        """Count over the target's own events that are in ``steps`` (event indices of ``graph``)."""
        own = [i for i in scope.own_events(graph) if i in steps]
        return cls(len(own), sum(i in scope.message_events for i in own))


def set_precision_recall(selected: AbstractSet[int], positives: AbstractSet[int]) -> Tuple[float, float]:
    """Precision and recall of a selected event set; an undefined ratio is NaN."""
    hits = len(selected & positives)
    return (hits / len(selected) if selected else math.nan, hits / len(positives) if positives else math.nan)
