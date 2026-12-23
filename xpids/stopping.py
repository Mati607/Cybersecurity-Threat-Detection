"""Deciding how many training units to remove from their scores alone.

Cleaning a training window needs a budget: how many of the highest-ranked
units to drop. Fixing it in advance removes benign units when the window
holds less corruption than assumed, and leaves corruption behind when it
holds more. The rules here read the budget off the distribution of the unit
scores themselves, so they need no label, no refit and no evaluation window:

* ``GAP`` cuts the ranking at the widest gap between consecutive scores. It
  has no parameter, and always removes at least one unit.
* ``OUTLIER`` removes the units whose robust z-score (distance from the
  median in units of the scaled median absolute deviation) exceeds a cut.
  It may remove nothing, which is the right answer for a clean window.

The cut of the outlier rule is a hyper-parameter. :func:`select_rule` picks a
rule on development windows whose corrupted units are known, by the F1 score
of the removed set; windows used for that must not be used to evaluate it.

Not responsible for: producing the scores, or refitting and evaluating a
detector on the cleaned window (see :mod:`xpids.cleaning`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import Enum
from statistics import median
from typing import AbstractSet, Dict, List, Mapping, Optional, Sequence, Tuple

from xpids.attribution.units import TrainingUnit
from xpids.cleaning import CleaningPlan, plan_from_scores

MAD_TO_STD = 1.4826
"""Scales the median absolute deviation to the standard deviation of normal data."""


def robust_z_scores(scores: Mapping[str, float]) -> Dict[str, float]:
    """Each unit's distance from the median score, in scaled median absolute deviations.

    When more than half of the scores are equal the deviation is zero; units
    at the median then get 0 and all others an infinite value of their sign.
    """
    if not scores:
        raise ValueError("no scores")
    if not all(math.isfinite(s) for s in scores.values()):
        raise ValueError("scores must be finite")
    centre = median(scores.values())
    scale = MAD_TO_STD * median(abs(s - centre) for s in scores.values())
    if scale > 0:
        return {u: (s - centre) / scale for u, s in scores.items()}
    return {u: math.copysign(math.inf, s - centre) if s != centre else 0.0 for u, s in scores.items()}


def widest_gap(scores: Mapping[str, float], max_budget: int) -> int:
    """Number of units above the widest gap in the descending ranking, at most ``max_budget`` (first gap on ties)."""
    ordered = sorted(scores.values(), reverse=True)
    if len(ordered) < 2 or max_budget < 1:
        return 0
    gaps = [a - b for a, b in zip(ordered, ordered[1:])][:max_budget]
    return gaps.index(max(gaps)) + 1


class StoppingKind(Enum):
    """How a rule turns unit scores into a budget."""

    GAP = "gap"
    OUTLIER = "outlier"


@dataclass(frozen=True)
class StoppingRule:
    """A rule that reads the cleaning budget off the unit scores, never above ``max_budget``."""

    kind: StoppingKind
    max_budget: int
    cut: Optional[float] = None

    def __post_init__(self) -> None:
        if self.max_budget < 1:
            raise ValueError("max_budget must be positive")
        if (self.kind is StoppingKind.OUTLIER) != (self.cut is not None):
            raise ValueError("the outlier rule needs a cut and the gap rule takes none")

    @property
    def name(self) -> str:
        """Short identifier, for example ``outlier@3.5``."""
        return self.kind.value if self.cut is None else f"{self.kind.value}@{self.cut:g}"

    def budget(self, scores: Mapping[str, float]) -> int:
        """How many of the highest-scored units to remove."""
        match self.kind:
            case StoppingKind.GAP:
                return widest_gap(scores, self.max_budget)
            case StoppingKind.OUTLIER:
                return min(self.max_budget, sum(z > self.cut for z in robust_z_scores(scores).values()))

    def plan(self, method: str, scores: Mapping[str, float], units: Sequence[TrainingUnit]) -> CleaningPlan:
        """The cleaning plan that removes this rule's budget from the top of the ranking."""
        return plan_from_scores(method, scores, units, self.budget(scores))


@dataclass(frozen=True)
class RemovalQuality:
    """How well a removed set matches the units that should have been removed.

    Removing nothing from a window with nothing to remove counts as perfect,
    and removing anything from it as zero precision and zero F1.
    """

    removed: int
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> Dict[str, float]:
        """Plain-dict form for JSON output."""
        return asdict(self)


def removal_quality(removed: AbstractSet[str], positives: AbstractSet[str]) -> RemovalQuality:
    """Precision, recall and F1 of ``removed`` against the corrupted units ``positives``."""
    hits = len(removed & positives)
    return RemovalQuality(
        removed=len(removed),
        precision=hits / len(removed) if removed else 1.0,
        recall=hits / len(positives) if positives else 1.0,
        f1=2 * hits / (len(removed) + len(positives)) if removed or positives else 1.0,
    )


@dataclass(frozen=True)
class DevelopmentWindow:
    """One window's unit scores together with its truly corrupted units, for choosing a rule."""

    scores: Mapping[str, float]
    units: Sequence[TrainingUnit]
    positives: AbstractSet[str]


@dataclass(frozen=True)
class RuleSelection:
    """The chosen rule and the mean F1 of every candidate on the development windows, in candidate order."""

    rule: StoppingRule
    mean_f1: Tuple[Tuple[str, float], ...]

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return {"rule": self.rule.name, "mean_f1": dict(self.mean_f1)}


def candidate_rules(cuts: Sequence[float], max_budget: int) -> List[StoppingRule]:
    """Outlier rules from the strictest cut to the loosest, then the gap rule."""
    outlier = [StoppingRule(StoppingKind.OUTLIER, max_budget, c) for c in sorted(cuts, reverse=True)]
    return [*outlier, StoppingRule(StoppingKind.GAP, max_budget)]


def select_rule(windows: Sequence[DevelopmentWindow], candidates: Sequence[StoppingRule]) -> RuleSelection:
    """The candidate with the highest mean removal F1 over ``windows``; the earlier candidate wins ties."""
    if not windows or not candidates:
        raise ValueError("need at least one window and one candidate")
    means = []
    for rule in candidates:
        f1 = [removal_quality(set(rule.plan("", w.scores, w.units).removed), w.positives).f1 for w in windows]
        means.append(math.fsum(f1) / len(f1))
    return RuleSelection(candidates[means.index(max(means))], tuple((r.name, m) for r, m in zip(candidates, means)))
