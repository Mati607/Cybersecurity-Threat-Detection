"""Training-data attribution for provenance detectors (milestone M3).

:mod:`xpids.attribution.units` defines the removable pieces of a training
window (executables as in the notebooks, single processes, process trees);
:mod:`xpids.attribution.loo` computes exact leave-group-out retraining
attributions and the retraining-noise floor they must exceed.
"""

from xpids.attribution.loo import (
    Aggregate,
    AttributionMatrix,
    RetrainingNoise,
    fraction_above,
    labels_from,
    leave_group_out,
    retraining_noise,
)
from xpids.attribution.units import TrainingUnit, UnitKind, remove_unit, training_units, units_containing

__all__ = [
    "Aggregate",
    "AttributionMatrix",
    "RetrainingNoise",
    "TrainingUnit",
    "UnitKind",
    "fraction_above",
    "labels_from",
    "leave_group_out",
    "remove_unit",
    "retraining_noise",
    "training_units",
    "units_containing",
]
