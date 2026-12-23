"""Paired comparisons of two conditions over benchmark seeds.

Every experiment in this repository runs its conditions on the same
benchmark seeds, so a comparison of two conditions should use the per-seed
differences rather than two separate means and spreads. With a handful of
seeds a normal approximation is not justified; the exact sign-flip test used
here assumes only that, if the two conditions were equivalent, each seed's
difference would be equally likely to have either sign.

With ``n`` seeds the smallest two-sided p-value the test can return is
``2 / 2**n`` (0.03125 for six seeds), so a small number of seeds limits how
strong the evidence can be whatever the size of the effect. The p-values are
not corrected for the number of comparisons made; :func:`holm_adjusted` does
that for a family of tests declared in advance.

Not responsible for: choosing the metric or the seeds, or averaging over
classifier seeds within one benchmark.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass
from typing import Dict, Mapping, Sequence

import numpy as np

MAX_EXACT_PAIRS = 16


@dataclass(frozen=True)
class PairedComparison:
    """Per-seed differences ``a - b`` of two conditions, summarised.

    ``wins`` and ``losses`` count the seeds with a positive and a negative
    difference (ties count as neither); ``p_value`` is the two-sided exact
    sign-flip p-value of the mean difference.
    """

    pairs: int
    mean_difference: float
    std_difference: float
    wins: int
    losses: int
    p_value: float

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return asdict(self)


def sign_flip_p_value(differences: Sequence[float]) -> float:
    """Two-sided exact sign-flip p-value of the mean of ``differences``.

    The fraction of the ``2**n`` sign assignments whose absolute mean is at
    least the observed one (the observed assignment included). Values within
    a relative 1e-12 of the observed one count as ties, so rounding does not
    change the result.
    """
    n = len(differences)
    if n == 0:
        raise ValueError("no differences")
    if n > MAX_EXACT_PAIRS:
        raise ValueError(f"exact test supports at most {MAX_EXACT_PAIRS} pairs, got {n}")
    values = np.asarray(differences, dtype=float)
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    sums = np.abs(signs @ values)
    observed = abs(values.sum())
    return float(np.mean(sums >= observed - 1e-12 * np.abs(values).sum()))


def paired_comparison(a: Sequence[float], b: Sequence[float]) -> PairedComparison:
    """Compare condition ``a`` with condition ``b``, whose entries belong to the same seeds in the same order."""
    if len(a) != len(b):
        raise ValueError(f"{len(a)} values against {len(b)}")
    differences = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if not np.all(np.isfinite(differences)):
        raise ValueError("every pair needs two finite values")
    return PairedComparison(
        pairs=len(differences),
        mean_difference=float(differences.mean()) if len(differences) else math.nan,
        std_difference=float(differences.std(ddof=1)) if len(differences) > 1 else 0.0,
        wins=int(np.sum(differences > 0)),
        losses=int(np.sum(differences < 0)),
        p_value=sign_flip_p_value(differences),
    )


def holm_adjusted(p_values: Mapping[str, float]) -> Dict[str, float]:
    """Holm's step-down adjustment of a family of p-values.

    Rejecting every hypothesis whose adjusted value is at most ``alpha``
    keeps the probability of any false rejection in the family at most
    ``alpha``, whatever the dependence between the tests.
    """
    if any(not 0.0 <= p <= 1.0 for p in p_values.values()):
        raise ValueError("p-values must lie between 0 and 1")
    adjusted: Dict[str, float] = {}
    running = 0.0
    for position, name in enumerate(sorted(p_values, key=p_values.__getitem__)):
        running = max(running, min(1.0, (len(p_values) - position) * p_values[name]))
        adjusted[name] = running
    return {name: adjusted[name] for name in p_values}
