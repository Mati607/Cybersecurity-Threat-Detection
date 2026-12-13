"""Training-data attribution for provenance detectors (milestone M3).

:mod:`xpids.attribution.units` defines the removable pieces of a training
window (executables as in the notebooks, single processes, process trees);
:mod:`xpids.attribution.loo` computes exact leave-group-out retraining
attributions.
"""

from xpids.attribution.loo import Aggregate, AttributionMatrix, fraction_above, labels_from, leave_group_out
from xpids.attribution.units import TrainingUnit, UnitKind, remove_unit, training_units, units_containing

__all__ = [
    "Aggregate",
    "AttributionMatrix",
    "TrainingUnit",
    "UnitKind",
    "fraction_above",
    "labels_from",
    "leave_group_out",
    "remove_unit",
    "training_units",
    "units_containing",
]
