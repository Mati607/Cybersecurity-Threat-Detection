"""Post-hoc explanations of FLASH-style detections at the level of provenance events."""

from xpids.explain.learned_masks import GnnExplanation, MaskConfig, event_mask_scores, gnn_explainer
from xpids.explain.local_model import LocalEventModel, MaskMode
from xpids.explain.methods import (
    gradient_scores,
    integrated_gradient_scores,
    occlusion_scores,
    random_scores,
    rarity_scores,
    shapley_scores,
)
from xpids.explain.quality import (
    Fidelity,
    MessageCoverage,
    StepRecovery,
    fidelity,
    jaccard,
    mean_pairwise_jaccard,
    set_precision_recall,
    top_events,
)
from xpids.explain.scope import EventScope

__all__ = [
    "EventScope",
    "Fidelity",
    "GnnExplanation",
    "LocalEventModel",
    "MaskConfig",
    "MaskMode",
    "MessageCoverage",
    "StepRecovery",
    "event_mask_scores",
    "fidelity",
    "gnn_explainer",
    "gradient_scores",
    "integrated_gradient_scores",
    "jaccard",
    "mean_pairwise_jaccard",
    "occlusion_scores",
    "random_scores",
    "rarity_scores",
    "set_precision_recall",
    "shapley_scores",
    "top_events",
]
