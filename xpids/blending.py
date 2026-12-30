"""Hedging a cleaning decision by keeping the detector from before it.

Removing suspicious training units helps when they hold attack activity and
hurts when they are unusual but benign, because the refitted detector no
longer knows that behaviour. Nothing in the unit scores says reliably which
of the two is the case. :class:`BlendedDetector` therefore keeps both
detectors, the one fitted before the removal and the one fitted after it, and
reports a weighted mean of their surprisals. Weight 0 ignores the removal,
weight 1 is ordinary cleaning, and values between them give the removed units
a reduced say. That is a down-weighting of the decision and not of the
training loss: each detector is fitted on its window at full weight.

The decision threshold is a quantile of the blended training scores. No score
in it comes from a detector fitted on the process it belongs to: processes
that stayed have cross-fitted scores from both detectors, and removed ones
are new to the detector fitted without them. :class:`ThresholdReference`
says whether the removed processes count. If they do, a mistaken removal does
not lower the threshold, and a correct one leaves it stricter than asked for.

Not responsible for: choosing what to remove, or fitting either detector.
"""

from __future__ import annotations

from enum import Enum
from typing import AbstractSet, Dict, Mapping

from xpids.detectors import RoutedDetector
from xpids.evaluation import upper_quantile
from xpids.graph import ProvenanceGraph


class ThresholdReference(Enum):
    """Whose training scores the threshold is a quantile of: the whole window's, or only the kept processes'."""

    WINDOW = "window"
    KEPT = "kept"


def blend(before: Mapping[str, float], after: Mapping[str, float], weight: float) -> Dict[str, float]:
    """``(1 - weight) * before + weight * after`` for every key; both need the same keys."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must lie between 0 and 1, got {weight}")
    if before.keys() != after.keys():
        raise ValueError("the two detectors scored different nodes")
    return {u: (1.0 - weight) * score + weight * after[u] for u, score in before.items()}


def scores_after_removal(after: RoutedDetector, original: ProvenanceGraph) -> Dict[str, float]:
    """Surprisal under ``after`` of every process that acts or is created in the ``original`` training window.

    Processes still in the cleaned window keep their cross-fitted values. The
    others, which ``after`` never saw as actors, are scored in the original
    graph.
    """
    kept = after.training_surprisals()
    by_node = after.score_by_node(original)
    return {u: kept.get(u, s) for u, s in by_node.items() if original.nodes[u].is_process()}


class BlendedDetector:
    """Weighted mean of a detector's surprisals before and after a removal of training units.

    ``before`` is calibrated on ``original`` and ``after`` on the same window
    without the ``removed`` processes.
    """

    def __init__(
        self,
        before: RoutedDetector,
        after: RoutedDetector,
        original: ProvenanceGraph,
        removed: AbstractSet[str],
        weight: float,
    ) -> None:
        self.before = before
        self.after = after
        self.removed = frozenset(removed)
        self.weight = weight
        self.training_scores = blend(before.training_surprisals(), scores_after_removal(after, original), weight)

    def score_by_node(self, graph: ProvenanceGraph) -> Dict[str, float]:
        """Blended surprisal of every node of ``graph``; files and flows score 0 as in both detectors."""
        return blend(self.before.score_by_node(graph), self.after.score_by_node(graph), self.weight)

    def threshold(self, quantile: float, reference: ThresholdReference = ThresholdReference.WINDOW) -> float:
        """The ``quantile`` of the blended training scores of the processes in ``reference``."""
        members = [
            s for u, s in self.training_scores.items()
            if reference is ThresholdReference.WINDOW or u not in self.removed
        ]
        return upper_quantile(members, quantile)
