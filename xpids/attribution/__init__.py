"""Training-data attribution for provenance detectors (milestone M3).

:mod:`xpids.attribution.units` defines the removable pieces of a training
window (executables as in the notebooks, single processes, process trees);
:mod:`xpids.attribution.loo` computes exact leave-group-out retraining
attributions and the retraining-noise floor they must exceed;
:mod:`xpids.attribution.tracin` estimates the same deltas from training
checkpoints without refitting; :mod:`xpids.attribution.influence` estimates
them from the fitted classifier's final layer with influence functions and
representer points, using the linear solvers of
:mod:`xpids.attribution.solvers`; :mod:`xpids.attribution.reoptimise`
re-optimises the final layer exactly, to a stationary point and without each
unit, as the reference those estimates approximate;
:mod:`xpids.attribution.whole_classifier` does both over every classifier
parameter, with Hessian and Gauss-Newton influence; :mod:`xpids.attribution.agreement` compares
an estimate with an exact reference; :mod:`xpids.attribution.quality`
judges unit rankings against the benchmark's planted contamination and
poisoning. :mod:`xpids.attribution.datamodels` retrains on random subsets of
the units to measure the linear datamodeling score and fit linear
datamodels, and :mod:`xpids.attribution.removal` retrains without a
ranking's top units to draw removal-and-retrain curves.
:mod:`xpids.attribution.trak` estimates the deltas TRAK-style, from random
projections of the per-node margin gradients of
:mod:`xpids.attribution.margins` over an ensemble of refits.
:mod:`xpids.attribution.selection` chooses an estimate's hyper-parameters on
fitting subsets and scores the choice on held-out ones.
:mod:`xpids.attribution.masking` attributes to training units that an
analyst has confirmed as attack activity, in place of known test attacks.
:mod:`xpids.attribution.token_ledger` computes the exact attributions of the
token-rarity detector from counts, without refitting it.
"""

from xpids.attribution.agreement import Agreement, agreement
from xpids.attribution.datamodels import (
    LinearDatamodelingScore,
    SubsetDesign,
    SubsetOutputs,
    linear_datamodel,
    linear_datamodeling_score,
    matrix_lds,
    sample_subsets,
    subset_outputs,
)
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
from xpids.attribution.masking import masking_scores
from xpids.attribution.quality import RankingQuality, random_scores, ranking_quality, units_from_process_scores
from xpids.attribution.removal import RemovalCurve, removal_curve
from xpids.attribution.reoptimise import (
    NewtonConfig,
    OptimisationTrace,
    ReoptimisedAttribution,
    ScaleDiagnostics,
    final_layer_leave_group_out,
    scale_diagnostics,
    stationary_detector,
)
from xpids.attribution.selection import (
    BootstrapChoice,
    CandidateFamily,
    Criterion,
    SelectionOutcome,
    bootstrap_choice_frequency,
    choose,
    pooled_choice,
    selection_outcome,
)
from xpids.attribution.solvers import Solver, SolverConfig
from xpids.attribution.token_ledger import TokenLedger
from xpids.attribution.tracin import TracInVariant, tracin
from xpids.attribution.trak import GramWeighting, TrakConfig, TrakEnsemble, trak
from xpids.attribution.units import TrainingUnit, UnitKind, remove_unit, training_units, units_containing
from xpids.attribution.whole_classifier import (
    Curvature,
    CurvatureSystem,
    Removal,
    classifier_leave_group_out,
    curvature_system,
    whole_classifier_influence,
)

__all__ = [
    "Aggregate",
    "Agreement",
    "AttributionMatrix",
    "BootstrapChoice",
    "CandidateFamily",
    "Criterion",
    "Curvature",
    "CurvatureSystem",
    "GramWeighting",
    "HessianDiagnostics",
    "InfluenceConfig",
    "InfluenceResult",
    "InfluenceVariant",
    "LinearDatamodelingScore",
    "NewtonConfig",
    "OptimisationTrace",
    "RankingQuality",
    "Removal",
    "RemovalCurve",
    "ReoptimisedAttribution",
    "RetrainingNoise",
    "ScaleDiagnostics",
    "SeedAveragedAttribution",
    "SelectionOutcome",
    "Solver",
    "SolverConfig",
    "SubsetDesign",
    "SubsetOutputs",
    "TokenLedger",
    "TracInVariant",
    "TrainingUnit",
    "TrakConfig",
    "TrakEnsemble",
    "UnitKind",
    "agreement",
    "bootstrap_choice_frequency",
    "choose",
    "classifier_leave_group_out",
    "curvature_system",
    "final_layer_leave_group_out",
    "fraction_above",
    "labels_from",
    "last_layer_influence",
    "leave_group_out",
    "linear_datamodel",
    "linear_datamodeling_score",
    "masking_scores",
    "matrix_lds",
    "pooled_choice",
    "random_scores",
    "ranking_quality",
    "removal_curve",
    "remove_unit",
    "retraining_noise",
    "sample_subsets",
    "scale_diagnostics",
    "seed_averaged_leave_group_out",
    "selection_outcome",
    "stationary_detector",
    "subset_outputs",
    "tracin",
    "training_units",
    "trak",
    "units_containing",
    "units_from_process_scores",
    "whole_classifier_influence",
]
