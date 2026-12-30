"""How likely contamination must be before cleaning is worth its cost.

A cleaning procedure that cannot recognise a clean window gains something on
contaminated windows and loses something on clean ones. Which matters more
depends on how often windows are contaminated, which an experiment with
planted contamination cannot say. What it can measure is the *break-even
prior*: the probability of contamination at which expected gain and loss
cancel. With mean change ``g`` on contaminated and ``-c`` on clean windows it
is ``c / (c + g)``; a defender who believes contamination to be more likely
than that gains by cleaning.

The value holds for one metric, one contamination rate and one kind of
attack, and weighs a unit of the metric equally on both kinds of window.

Not responsible for: testing whether either change differs from zero (see
:mod:`xpids.paired`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Sequence

import numpy as np


def break_even_prior(change_contaminated: float, change_clean: float) -> float:
    """Smallest probability of contamination at which the expected change is not negative.

    0 if cleaning costs nothing on clean windows, and infinite if it does not
    help on contaminated ones. Two changes of exactly zero give 0.
    """
    if change_clean >= 0.0 and change_contaminated >= 0.0:
        return 0.0
    if change_contaminated <= 0.0:
        return math.inf
    return -change_clean / (change_contaminated - change_clean)


@dataclass(frozen=True)
class BreakEven:
    """A break-even prior with a percentile bootstrap interval over benchmark seeds.

    ``low`` and ``high`` may be infinite; ``never_fraction`` is the share of
    resamples in which cleaning did not help on contaminated windows.
    """

    prior: float
    low: float
    high: float
    never_fraction: float

    def to_dict(self) -> Dict[str, Optional[float]]:
        """Plain-dict form for JSON output, with ``None`` for infinite values, which JSON cannot represent."""
        return {k: None if math.isinf(v) else v for k, v in asdict(self).items()}


def bootstrap_break_even(
    contaminated: Sequence[float], clean: Sequence[float], resamples: int = 2000, level: float = 0.95, seed: int = 0
) -> BreakEven:
    """Break-even prior of the mean per-seed changes, resampling seeds.

    Entry ``i`` of both sequences belongs to the same benchmark seed, so both
    are resampled together. With around ten seeds the interval is only a rough
    guide to the uncertainty.
    """
    if len(contaminated) != len(clean) or not contaminated:
        raise ValueError(f"need equally many changes, at least one: {len(contaminated)} against {len(clean)}")
    if not 0.0 < level < 1.0 or resamples < 1:
        raise ValueError("level must lie strictly between 0 and 1, and resamples be positive")
    pairs = np.column_stack([contaminated, clean])
    draws = np.random.default_rng(seed).integers(len(pairs), size=(resamples, len(pairs)))
    priors = np.sort([break_even_prior(*pairs[rows].mean(axis=0)) for rows in draws])
    tail = (1.0 - level) / 2.0
    low, high = (float(priors[round(q * (resamples - 1))]) for q in (tail, 1.0 - tail))
    return BreakEven(break_even_prior(*pairs.mean(axis=0)), low, high, float(np.mean(np.isinf(priors))))
