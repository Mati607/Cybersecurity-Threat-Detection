"""Which training units make a confirmed training unit look normal.

Leave-group-out attribution explains the scores of known attacks, which so
far came from a test window. Once an analyst has confirmed that a *training*
unit is attack activity, that unit can take their place: it is left out of
the training window, scored like unseen data, and every remaining unit is
attributed by how much its removal would raise that score. Units with the
same kind of attack share the confirmed unit's rare tokens and come first,
even if each looked ordinary because of the others.

No incident is needed, only one confirmation. The result depends on that
confirmation being right: from a benign unit the same computation leads to
other instances of the same benign program.

Not responsible for: finding the first unit, or deciding how many to inspect
(see :mod:`xpids.review`).
"""

from __future__ import annotations

from typing import AbstractSet, Dict, Sequence

from xpids.attribution.datamodels import remove_units
from xpids.attribution.loo import Aggregate, DetectorFactory, LabelLookup, leave_group_out
from xpids.attribution.units import TrainingUnit
from xpids.graph import ProvenanceGraph


def masking_scores(
    factory: DetectorFactory,
    train: ProvenanceGraph,
    labels: LabelLookup,
    units: Sequence[TrainingUnit],
    confirmed: AbstractSet[str],
    aggregate: Aggregate = Aggregate.MEAN,
) -> Dict[str, float]:
    """Leave-group-out attribution of every unconfirmed unit to the processes of the ``confirmed`` ones.

    The detector is never fitted on a confirmed unit; the confirmed processes
    are scored in the original ``train`` graph. Costs one fit per unconfirmed
    unit and one more.
    """
    known = [u for u in units if u.unit_id in confirmed]
    if len(known) != len(confirmed) or not known:
        raise ValueError("need at least one confirmed unit, all of them among the training units")
    others = [u for u in units if u.unit_id not in confirmed]
    targets = sorted({p for u in known for p in u.processes})
    matrix = leave_group_out(factory, remove_units(train, known), labels, train, targets, others)
    return matrix.unit_scores(aggregate)
