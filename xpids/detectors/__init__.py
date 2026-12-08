"""Node-level anomaly detectors for provenance graphs.

Every detector implements :class:`~xpids.detectors.base.NodeDetector`: it is
fitted on a training graph with its (possibly noisy) node-type labels and
returns one anomaly score per node of any graph, higher meaning more
suspicious. The baselines here need no learned embeddings; the FLASH-style
graph detector of milestone M2 will implement the same interface.
"""

from xpids.detectors.base import NodeDetector
from xpids.detectors.baselines import NaiveBayesTypeDetector, TokenRarityDetector, VocabularyDetector

__all__ = ["NaiveBayesTypeDetector", "NodeDetector", "TokenRarityDetector", "VocabularyDetector"]
