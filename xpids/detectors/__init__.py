"""Node-level anomaly detectors for provenance graphs.

Every detector implements :class:`~xpids.detectors.base.NodeDetector`: it is
fitted on a training graph with its (possibly noisy) node-type labels and
returns one anomaly score per node of any graph, higher meaning more
suspicious. The baselines need no learned embeddings; :class:`FlashDetector` is the
FLASH-style graph detector of milestone M2.
"""

from xpids.detectors.base import NodeDetector
from xpids.detectors.baselines import NaiveBayesTypeDetector, TokenRarityDetector, VocabularyDetector
from xpids.detectors.flash import (
    DroppedMessages,
    FlashConfig,
    FlashDetector,
    FrozenEmbeddingFlash,
    ImputedParentFlash,
    MessageAblatedFlash,
)

__all__ = [
    "DroppedMessages",
    "FlashConfig",
    "FlashDetector",
    "FrozenEmbeddingFlash",
    "ImputedParentFlash",
    "MessageAblatedFlash",
    "NaiveBayesTypeDetector",
    "NodeDetector",
    "TokenRarityDetector",
    "VocabularyDetector",
]
