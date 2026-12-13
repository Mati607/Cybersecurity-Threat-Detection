"""Training-data attribution for provenance detectors (milestone M3).

:mod:`xpids.attribution.units` defines the removable pieces of a training
window (executables as in the notebooks, single processes, process trees).
"""

from xpids.attribution.units import TrainingUnit, UnitKind, remove_unit, training_units, units_containing

__all__ = ["TrainingUnit", "UnitKind", "remove_unit", "training_units", "units_containing"]
