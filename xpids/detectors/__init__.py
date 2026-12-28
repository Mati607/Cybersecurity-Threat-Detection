"""Node-level anomaly detectors for provenance graphs.

Every detector implements :class:`~xpids.detectors.base.NodeDetector`: it is
fitted on a training graph with its (possibly noisy) node-type labels and
returns one anomaly score per node of any graph, higher meaning more
suspicious. The baselines need no learned embeddings; :class:`FlashDetector` is the
FLASH-style graph detector of milestone M2, and :class:`RoutedDetector` scores
processes with and without a recorded parent by different detectors on one scale.
"""

from xpids.detectors.base import NodeDetector
from xpids.detectors.baselines import NaiveBayesTypeDetector, TokenRarityDetector, VocabularyDetector
from xpids.detectors.composition import ReferenceComposition, reference_composition
from xpids.detectors.crossfit import DetectorFactory, cross_fitted_scores
from xpids.detectors.distance import NeighbourDistanceDetector
from xpids.detectors.flash import (
    DroppedMessages,
    FlashConfig,
    FlashDetector,
    FrozenEmbeddingFlash,
    ImputedParentFlash,
    MessageAblatedFlash,
)
from xpids.detectors.reference import KEEP_ALL, ReferenceKind, ReferenceRule
from xpids.detectors.routed import (
    CrossFitted,
    RoutedDetector,
    ScaleScope,
    Stratum,
    TailModel,
    TailScale,
    process_strata,
)

__all__ = [
    "CrossFitted",
    "DetectorFactory",
    "DroppedMessages",
    "FlashConfig",
    "FlashDetector",
    "FrozenEmbeddingFlash",
    "KEEP_ALL",
    "ImputedParentFlash",
    "MessageAblatedFlash",
    "NaiveBayesTypeDetector",
    "NeighbourDistanceDetector",
    "NodeDetector",
    "ReferenceComposition",
    "ReferenceKind",
    "ReferenceRule",
    "RoutedDetector",
    "ScaleScope",
    "Stratum",
    "TailModel",
    "TailScale",
    "TokenRarityDetector",
    "VocabularyDetector",
    "cross_fitted_scores",
    "process_strata",
    "reference_composition",
]
