"""Removing training units in rounds, re-scoring the rest after each round.

A detector can rank its own training units by how anomalous they look to
versions of itself that were not fitted on them. Such a ranking needs no
known attack, but several units holding the same kind of attack vouch for
each other: whichever one is held out, the others are still in the training
data and make its behaviour look familiar. Removing the most anomalous units,
refitting, and scoring what remains gives the masked ones a second chance to
stand out.

A round costs a full cross-fit, so the units of one round are removed
together. With a single round the procedure is the one-shot removal of
:func:`xpids.cleaning.plan_from_scores`.

Not responsible for: scoring units (the caller passes a function), or
choosing the budget. Nothing here can tell that a window is clean: the budget
is always spent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, FrozenSet, List, Mapping, Sequence, Tuple

from xpids.attribution.units import TrainingUnit
from xpids.cleaning import CleaningPlan, plan_from_scores

UnitRescorer = Callable[[FrozenSet[str]], Mapping[str, float]]
"""Scores of the units that remain once the given units are removed; higher is removed first."""


@dataclass(frozen=True)
class RoundedRemoval:
    """The units removed in each round, in the order they were chosen."""

    rounds: Tuple[Tuple[str, ...], ...]

    def plan(self, method: str) -> CleaningPlan:
        """All rounds together as one cleaning plan."""
        return CleaningPlan(method, tuple(u for chosen in self.rounds for u in chosen))


def round_sizes(budget: int, per_round: int) -> List[int]:
    """Units to remove in each round: ``per_round`` until the budget is spent, the rest in the last round."""
    if budget < 0 or per_round < 1:
        raise ValueError("need a non-negative budget and at least one unit per round")
    full, rest = divmod(budget, per_round)
    return [per_round] * full + ([rest] if rest else [])


def clean_in_rounds(
    units: Sequence[TrainingUnit], rescore: UnitRescorer, budget: int, per_round: int
) -> RoundedRemoval:
    """Remove ``budget`` units, the ``per_round`` highest-scored remaining ones at a time (ties by unit order).

    ``rescore`` is called once per round, first with an empty set. It may
    return scores for removed units as well; they are ignored.
    """
    if budget >= len(units):
        raise ValueError(f"budget must be below the number of units ({len(units)}), got {budget}")
    rounds: List[Tuple[str, ...]] = []
    removed: FrozenSet[str] = frozenset()
    for size in round_sizes(budget, per_round):
        remaining = [u for u in units if u.unit_id not in removed]
        scores = rescore(removed)
        chosen = plan_from_scores("", {u.unit_id: scores[u.unit_id] for u in remaining}, remaining, size).removed
        rounds.append(chosen)
        removed |= set(chosen)
    return RoundedRemoval(tuple(rounds))
