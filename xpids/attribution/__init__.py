"""Training-data attribution for provenance detectors (milestone M3).

:mod:`xpids.attribution.units` defines the removable pieces of a training
window (executables as in the notebooks, single processes, process trees);
:mod:`xpids.attribution.loo` computes exact leave-group-out retraining
attributions and the retraining-noise floor they must exceed;
:mod:`xpids.attribution.quality` judges unit rankings against the
benchmark's planted contamination and poisoning.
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
from xpids.attribution.quality import RankingQuality, random_scores, ranking_quality, units_from_process_scores
from xpids.attribution.units import TrainingUnit, UnitKind, remove_unit, training_units, units_containing

__all__ = [
    "Aggregate",
    "AttributionMatrix",
    "RankingQuality",
    "RetrainingNoise",
    "TrainingUnit",
    "UnitKind",
    "fraction_above",
    "labels_from",
    "leave_group_out",
    "random_scores",
    "ranking_quality",
    "remove_unit",
    "retraining_noise",
    "training_units",
    "units_containing",
    "units_from_process_scores",
]
