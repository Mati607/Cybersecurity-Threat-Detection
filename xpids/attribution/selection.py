"""Choosing an attribution estimate's hyper-parameters on subsets it is not scored on.

Most cheap attribution estimates have settings that change their quality:
TRAK's projection dimension, ensemble size and damping, and the damping of
influence functions. Picking the setting with the best linear datamodeling
score (LDS) on the same subsets the score is then reported on overstates how
good the estimate is. This module makes the selection explicit and keeps it
apart from the evaluation:

* a :class:`CandidateFamily` lists the settings of one estimate in a fixed
  order (the order breaks ties, so list the cheaper or more conservative
  settings first);
* :func:`choose` picks the setting with the highest criterion value on the
  fitting subsets;
* :func:`selection_outcome` then reports the chosen setting's LDS on the
  held-out subsets, together with two diagnostics that only the held-out
  values can give: the optimism of the selection (fit LDS minus held-out LDS
  of the chosen setting) and its regret (the best held-out LDS of any
  setting minus that of the chosen one). The best held-out setting is an
  oracle and never a reportable result;
* :func:`bootstrap_choice_frequency` resamples the fitting subsets to show
  how stable the choice is;
* :func:`pooled_choice` picks one setting for several benchmark seeds from
  the mean of their fitting-subset values.

Not responsible for: computing estimates or refitting on subsets (see
:mod:`xpids.attribution.datamodels`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

from xpids.attribution.agreement import spearman
from xpids.attribution.datamodels import (
    LinearDatamodelingScore,
    SubsetOutputs,
    additive_predictions,
    linear_datamodeling_score,
    matrix_lds,
)
from xpids.attribution.loo import AttributionMatrix


class Criterion(Enum):
    """Which field of :class:`~xpids.attribution.datamodels.LinearDatamodelingScore` a selection maximises."""

    MEAN = "mean"
    AGGREGATE = "aggregate"

    def value_of(self, score: LinearDatamodelingScore) -> float:
        """The selected field of ``score``."""
        match self:
            case Criterion.MEAN:
                return score.mean
            case Criterion.AGGREGATE:
                return score.aggregate


@dataclass(frozen=True)
class CandidateFamily:
    """The settings of one estimate, as names of attribution matrices, in tie-breaking order."""

    name: str
    candidates: Tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError(f"family {self.name!r} has no candidates")
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError(f"family {self.name!r} lists a candidate twice")


def choose(values: Mapping[str, float], order: Sequence[str]) -> str:
    """The name in ``order`` with the highest finite value; ties go to the earliest name.

    Names missing from ``values`` or with a ``nan`` value are skipped.
    """
    best, best_value = None, -math.inf
    for name in order:
        value = values.get(name, math.nan)
        if not math.isnan(value) and value > best_value:
            best, best_value = name, value
    if best is None:
        raise ValueError("no candidate has a finite criterion value")
    return best


def lds_values(
    matrices: Mapping[str, AttributionMatrix], names: Sequence[str], outputs: SubsetOutputs, criterion: Criterion
) -> Dict[str, float]:
    """The criterion value of every named matrix's LDS on ``outputs``."""
    return {name: criterion.value_of(matrix_lds(matrices[name], outputs)) for name in names}


@dataclass(frozen=True)
class SelectionOutcome:
    """One family's choice on the fitting subsets and how it fares on the held-out ones.

    ``fit`` and ``held_out`` hold every candidate's criterion value; ``oracle``
    is the candidate with the best held-out value, recorded only to measure
    ``regret``.
    """

    family: str
    chosen: str
    oracle: str
    fit: Dict[str, float]
    held_out: Dict[str, float]

    @property
    def chosen_fit(self) -> float:
        """Criterion value of the chosen setting on the fitting subsets."""
        return self.fit[self.chosen]

    @property
    def chosen_held_out(self) -> float:
        """Criterion value of the chosen setting on the held-out subsets: the reportable number."""
        return self.held_out[self.chosen]

    @property
    def optimism(self) -> float:
        """How much the fitting subsets overstate the chosen setting."""
        return self.chosen_fit - self.chosen_held_out

    @property
    def regret(self) -> float:
        """How far the chosen setting is below the best held-out setting (never negative)."""
        return self.held_out[self.oracle] - self.chosen_held_out

    def rank_agreement(self) -> float:
        """Spearman correlation over candidates between their fit and held-out values (``nan`` if undefined)."""
        names = [n for n in self.fit if not (math.isnan(self.fit[n]) or math.isnan(self.held_out[n]))]
        if len(names) < 2:
            return math.nan
        return spearman(np.array([self.fit[n] for n in names]), np.array([self.held_out[n] for n in names]))

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return {
            "family": self.family,
            "chosen": self.chosen,
            "oracle": self.oracle,
            "chosen_fit": self.chosen_fit,
            "chosen_held_out": self.chosen_held_out,
            "optimism": self.optimism,
            "regret": self.regret,
            "rank_agreement": self.rank_agreement(),
            "fit": dict(self.fit),
            "held_out": dict(self.held_out),
        }


def selection_outcome(
    family: CandidateFamily,
    matrices: Mapping[str, AttributionMatrix],
    fit: SubsetOutputs,
    held_out: SubsetOutputs,
    criterion: Criterion = Criterion.MEAN,
) -> SelectionOutcome:
    """Choose ``family``'s setting on ``fit`` and score every setting on ``held_out``."""
    fit_values = lds_values(matrices, family.candidates, fit, criterion)
    held_values = lds_values(matrices, family.candidates, held_out, criterion)
    chosen = choose(fit_values, family.candidates)
    oracle = choose(held_values, family.candidates)
    return SelectionOutcome(family.name, chosen, oracle, fit_values, held_values)


def pooled_choice(per_seed_fit: Sequence[Mapping[str, float]], order: Sequence[str]) -> str:
    """One setting for every seed: the highest mean fitting-subset value over seeds, ties to the earliest name.

    A candidate with a ``nan`` value on any seed is skipped.
    """
    if not per_seed_fit:
        raise ValueError("need at least one seed")
    means = {}
    for name in order:
        values = [row.get(name, math.nan) for row in per_seed_fit]
        means[name] = math.nan if any(math.isnan(v) for v in values) else float(np.mean(values))
    return choose(means, order)


@dataclass(frozen=True)
class BootstrapChoice:
    """How often each setting was chosen over bootstrap resamples of the fitting subsets.

    ``frequencies`` maps every candidate to the fraction of decided resamples
    that chose it; ``undecided`` counts resamples in which no candidate had a
    finite criterion value (for example when every drawn subset is the same).
    """

    frequencies: Dict[str, float]
    resamples: int
    undecided: int

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return {"frequencies": dict(self.frequencies), "resamples": self.resamples, "undecided": self.undecided}


def bootstrap_choice_frequency(
    family: CandidateFamily,
    matrices: Mapping[str, AttributionMatrix],
    fit: SubsetOutputs,
    resamples: int,
    seed: int,
    criterion: Criterion = Criterion.MEAN,
) -> BootstrapChoice:
    """How often each setting is chosen when the fitting subsets are resampled with replacement.

    Each resample draws ``len(fit)`` subsets with replacement and applies
    :func:`choose` to the criterion values on them.
    """
    if resamples < 1:
        raise ValueError("resamples must be positive")
    rng = np.random.default_rng(seed)
    actual = fit.mean()
    predicted = {name: additive_predictions(matrices[name], fit.design) for name in family.candidates}
    counts = dict.fromkeys(family.candidates, 0)
    undecided = 0
    for _ in range(resamples):
        rows = rng.integers(0, len(actual), size=len(actual))
        values = {
            name: criterion.value_of(linear_datamodeling_score(p[rows], actual[rows])) for name, p in predicted.items()
        }
        if all(math.isnan(v) for v in values.values()):
            undecided += 1
            continue
        counts[choose(values, family.candidates)] += 1
    decided = max(resamples - undecided, 1)
    return BootstrapChoice({name: count / decided for name, count in counts.items()}, resamples, undecided)
