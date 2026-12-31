"""Asking an analyst about training units before removing them.

Removing the units a detector finds most unusual also removes rare benign
programs, and on a clean window it removes nothing else. Here a unit is
removed only after an analyst has looked at it and confirmed that it is
attack activity. The analyst's time is the budget: a review *inspects* a
fixed number of units, however few of them are confirmed.

Every confirmation is new knowledge, so the order of the remaining units may
depend on what has been confirmed so far. :func:`review` asks for scores
again after each confirmation, through the same kind of function that
:func:`xpids.self_cleaning.clean_in_rounds` uses, except that the set it
passes holds confirmed units and not all removed ones. :func:`interleaved`
merges two rankings into one.

The analyst is simulated from the planted ground truth, with optional errors
in both directions (:class:`SimulatedAnalyst`). A real analyst's errors would
not be independent between units: units that look alike are likely to be
misjudged alike.

Not responsible for: computing scores, or removing anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet, Dict, FrozenSet, List, Mapping, Sequence, Tuple

import numpy as np

from xpids.attribution.removal import ranked_units
from xpids.attribution.units import TrainingUnit
from xpids.cleaning import CleaningPlan
from xpids.self_cleaning import UnitRescorer


@dataclass(frozen=True)
class SimulatedAnalyst:
    """Judges units from the ground truth, wrongly at given rates.

    ``miss_rate`` is the probability that an attack unit is taken for benign,
    ``false_confirm_rate`` that a benign unit is taken for an attack. Each
    unit's verdict is drawn once from ``seed`` and does not depend on when it
    is inspected, so two review orders meet the same analyst.
    """

    miss_rate: float = 0.0
    false_confirm_rate: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if not (0.0 <= self.miss_rate <= 1.0 and 0.0 <= self.false_confirm_rate <= 1.0):
            raise ValueError("error rates must lie between 0 and 1")

    def confirmed_units(self, units: Sequence[TrainingUnit], attacks: AbstractSet[str]) -> FrozenSet[str]:
        """The units this analyst would confirm as attack activity if asked about every one."""
        draws = np.random.default_rng(self.seed).random(len(units))
        return frozenset(
            u.unit_id
            for u, draw in zip(units, draws)
            if (draw >= self.miss_rate if u.unit_id in attacks else draw < self.false_confirm_rate)
        )


@dataclass(frozen=True)
class ReviewLog:
    """What was inspected, in order, and which of it was confirmed."""

    inspected: Tuple[str, ...]
    confirmed: Tuple[str, ...]

    def plan(self, method: str) -> CleaningPlan:
        """Removal of the confirmed units."""
        return CleaningPlan(method, self.confirmed)

    def found_after(self, attacks: AbstractSet[str]) -> List[int]:
        """Number of ``attacks`` confirmed after the first, second, ... inspection."""
        hits = set(self.confirmed) & attacks
        return np.cumsum([u in hits for u in self.inspected], dtype=int).tolist()

    def to_row(self, attacks: AbstractSet[str]) -> Dict[str, float]:
        """Counts for a results file; ``found_share`` is NaN when there was nothing to find."""
        found = len(set(self.confirmed) & attacks)
        return {
            "inspected": float(len(self.inspected)),
            "confirmed": float(len(self.confirmed)),
            "found": float(found),
            "found_share": found / len(attacks) if attacks else float("nan"),
        }


def review(
    units: Sequence[TrainingUnit], rescore: UnitRescorer, would_confirm: AbstractSet[str], budget: int
) -> ReviewLog:
    """Inspect ``budget`` units one at a time, always the highest-scored one not yet inspected.

    ``rescore`` is called with the confirmed units, first with an empty set
    and then after every confirmation, and may return scores for inspected
    units as well; ties go to the earlier unit. A unit is confirmed if it is
    in ``would_confirm``.
    """
    if not 0 <= budget <= len(units):
        raise ValueError(f"budget must lie between 0 and {len(units)}, got {budget}")
    inspected: List[str] = []
    confirmed: List[str] = []
    queue: List[str] = []
    for _ in range(budget):
        if not inspected or inspected[-1] in would_confirm:
            remaining = [u for u in units if u.unit_id not in inspected]
            queue = ranked_units(rescore(frozenset(confirmed)), remaining)
        inspected.append(queue.pop(0))
        if inspected[-1] in would_confirm:
            confirmed.append(inspected[-1])
    return ReviewLog(tuple(inspected), tuple(confirmed))


def interleaved(
    first: Mapping[str, float], second: Mapping[str, float], units: Sequence[TrainingUnit]
) -> Dict[str, float]:
    """Scores that rank ``units`` by their better rank in two rankings, ``first`` winning ties.

    The top of the result alternates between the two rankings, skipping units
    already listed, so neither can exhaust a budget with its own mistakes.
    """
    ranks = [{u: i for i, u in enumerate(ranked_units(s, units))} for s in (first, second)]
    return {u.unit_id: -float(min(2 * ranks[0][u.unit_id], 2 * ranks[1][u.unit_id] + 1)) for u in units}
