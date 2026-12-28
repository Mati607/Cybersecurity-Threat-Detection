"""What a calibration sample is made of, against planted ground truth.

A reference rule sees scores only. These measures say what it did: how much
of the planted contamination it dropped, how many benign processes it dropped
with it, and what is left. They use the ground truth and are for analysis;
no detector may read them.

Not responsible for: detection quality (see :mod:`xpids.evaluation`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import AbstractSet, Dict

from xpids.detectors.routed import RoutedDetector, Stratum, process_strata
from xpids.graph import ProvenanceGraph


@dataclass(frozen=True)
class ReferenceComposition:
    """The training processes behind one stratum's final scale.

    ``planted_share`` is the contaminated fraction of all candidates and
    ``remaining_share`` that of the kept ones. ``dropped_contaminated`` and
    ``dropped_benign`` are the fractions of each kind that were dropped, NaN
    when the candidates hold none of that kind. ``flagging_score`` is the
    unscaled score above which a process is flagged, the number that a
    stretched tail inflates; for a route with several components it is a sum
    of surprisals.
    """

    candidates: int
    planted_share: float
    remaining_share: float
    dropped_contaminated: float
    dropped_benign: float
    flagging_score: float

    def to_dict(self) -> Dict[str, float]:
        """Plain-dict form for JSON output."""
        return asdict(self)


def reference_composition(
    detector: RoutedDetector, graph: ProvenanceGraph, contaminated: AbstractSet[str], surprisal: float
) -> Dict[Stratum, ReferenceComposition]:
    """Composition of each stratum's reference in a detector calibrated on ``graph``."""
    strata = process_strata(graph)
    result = {}
    for stratum in Stratum:
        candidates = set(detector.scope.members(strata, stratum))
        kept = set(detector.references[stratum])
        planted, benign = candidates & contaminated, candidates - contaminated
        result[stratum] = ReferenceComposition(
            candidates=len(candidates),
            planted_share=len(planted) / len(candidates),
            remaining_share=len(kept & planted) / len(kept),
            dropped_contaminated=_fraction(planted - kept, planted),
            dropped_benign=_fraction(benign - kept, benign),
            flagging_score=detector.scales[stratum].final.flagging_score(surprisal),
        )
    return result


def _fraction(part: AbstractSet[str], whole: AbstractSet[str]) -> float:
    return len(part) / len(whole) if whole else math.nan
