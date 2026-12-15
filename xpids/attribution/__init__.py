"""Training-data attribution for provenance detectors (milestone M3).

:mod:`xpids.attribution.units` defines the removable pieces of a training
window (executables as in the notebooks, single processes, process trees);
:mod:`xpids.attribution.loo` computes exact leave-group-out retraining
attributions and the retraining-noise floor they must exceed;
:mod:`xpids.attribution.tracin` estimates the same deltas from training
checkpoints without refitting; :mod:`xpids.attribution.influence` estimates
them from the fitted classifier's final layer with influence functions and
representer points, using the linear solvers of
:mod:`xpids.attribution.solvers`; :mod:`xpids.attribution.agreement` compares
an estimate with an exact reference; :mod:`xpids.attribution.quality`
judges unit rankings against the benchmark's planted contamination and
poisoning.
"""

from xpids.attribution.agreement import Agreement, agreement
from xpids.attribution.influence import (
    HessianDiagnostics,
    InfluenceConfig,
    InfluenceResult,
    InfluenceVariant,
    last_layer_influence,
)
from xpids.attribution.loo import (
    Aggregate,
    AttributionMatrix,
    RetrainingNoise,
    SeedAveragedAttribution,
    fraction_above,
    labels_from,
    leave_group_out,
    retraining_noise,
    seed_averaged_leave_group_out,
)
from xpids.attribution.quality import RankingQuality, random_scores, ranking_quality, units_from_process_scores
from xpids.attribution.solvers import Solver, SolverConfig
from xpids.attribution.tracin import TracInVariant, tracin
from xpids.attribution.units import TrainingUnit, UnitKind, remove_unit, training_units, units_containing

__all__ = [
    "Aggregate",
    "Agreement",
    "AttributionMatrix",
    "HessianDiagnostics",
    "InfluenceConfig",
    "InfluenceResult",
    "InfluenceVariant",
    "RankingQuality",
    "RetrainingNoise",
    "SeedAveragedAttribution",
    "Solver",
    "SolverConfig",
    "TracInVariant",
    "TrainingUnit",
    "UnitKind",
    "agreement",
    "fraction_above",
    "labels_from",
    "last_layer_influence",
    "leave_group_out",
    "random_scores",
    "ranking_quality",
    "remove_unit",
    "retraining_noise",
    "seed_averaged_leave_group_out",
    "tracin",
    "training_units",
    "units_containing",
    "units_from_process_scores",
]
