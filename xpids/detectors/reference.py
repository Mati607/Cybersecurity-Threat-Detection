"""Which training scores a calibration sample keeps.

A detector's scores are calibrated against training scores that are assumed
benign. If the training window holds attack activity, some of those scores
belong to attacks, usually near the top, exactly where a decision threshold or
a tail estimate looks. A :class:`ReferenceRule` drops suspicious scores from
the sample without using any label:

* ``ALL`` keeps everything;
* ``TRIM`` drops a fixed fraction from the top, whether or not anything is
  wrong with it, so on a clean window it always raises the false-alarm rate;
* ``OUTLIER`` drops scores more than a cut above the median, in scaled median
  absolute deviations. It can keep everything, and fewer than half of the
  scores being attacks cannot move its reference point arbitrarily far.

Dropping scores calibrates against a sample that is more benign than the
window claims to be. It does not repair a detector that was fitted on the
attack activity itself.

Not responsible for: fitting detectors, or removing training data (see
:mod:`xpids.cleaning`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import List, Mapping, Optional, Sequence

from xpids.robust import median_and_scale


class ReferenceKind(Enum):
    """How a rule chooses the scores to drop."""

    ALL = "all"
    TRIM = "trim"
    OUTLIER = "outlier"


@dataclass(frozen=True)
class ReferenceRule:
    """A label-free choice of the training scores to calibrate against.

    ``amount`` is the dropped fraction for ``TRIM`` and the cut for
    ``OUTLIER``; ``ALL`` takes none.
    """

    kind: ReferenceKind = ReferenceKind.ALL
    amount: Optional[float] = None

    def __post_init__(self) -> None:
        if (self.kind is ReferenceKind.ALL) != (self.amount is None):
            raise ValueError("the trim and outlier rules need an amount and the rule that keeps all takes none")
        if self.kind is ReferenceKind.TRIM and not 0.0 < self.amount < 1.0:
            raise ValueError("the trimmed fraction must be in (0, 1)")
        if self.kind is ReferenceKind.OUTLIER and self.amount <= 0.0:
            raise ValueError("the outlier cut must be positive")

    @classmethod
    def from_table(cls, table: Mapping) -> "ReferenceRule":
        """Rule from a TOML table such as ``{kind = "outlier", amount = 3.0}``."""
        return cls(ReferenceKind(table["kind"]), table.get("amount"))

    @property
    def name(self) -> str:
        """Short identifier, for example ``outlier@3``."""
        return self.kind.value if self.amount is None else f"{self.kind.value}@{self.amount:g}"

    def upper_limit(self, scores: Sequence[float]) -> float:
        """The highest score that is kept.

        ``TRIM`` keeps the ``ceil((1 - amount) * n)`` lowest scores and any
        that tie with the highest of them. When more than half of the scores
        are equal there is no spread to judge outliers by, and ``OUTLIER``
        keeps everything.
        """
        if not scores:
            raise ValueError("no scores")
        match self.kind:
            case ReferenceKind.ALL:
                return math.inf
            case ReferenceKind.TRIM:
                # The tolerance keeps ceil(0.9 * 10) at 9 when the product rounds up.
                kept = math.ceil((1.0 - self.amount) * len(scores) - 1e-9)
                return sorted(scores)[max(1, kept) - 1]
            case ReferenceKind.OUTLIER:
                centre, scale = median_and_scale(scores)
                return centre + self.amount * scale if scale > 0 else math.inf

    def keep(self, scores: Sequence[float]) -> List[bool]:
        """Whether each of ``scores`` stays in the sample."""
        limit = self.upper_limit(scores)
        return [s <= limit for s in scores]


KEEP_ALL = ReferenceRule()
