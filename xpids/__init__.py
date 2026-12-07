"""Explainable provenance-based intrusion detection (xpids).

Research library for training, explaining and debugging provenance-graph
intrusion detectors in the style of FLASH (Rehman et al., IEEE S&P 2024).
The core data model and the synthetic benchmark generator use only the
Python standard library; numerical components live behind the ``research``
optional-dependency group.
"""

from xpids.graph import (
    EventType,
    NodeType,
    ObjectProperties,
    ProvenanceEvent,
    ProvenanceGraph,
    ProvenanceNode,
)
from xpids.truth import AttackChain, GroundTruth, NodeLabel

__all__ = [
    "AttackChain",
    "EventType",
    "GroundTruth",
    "NodeLabel",
    "NodeType",
    "ObjectProperties",
    "ProvenanceEvent",
    "ProvenanceGraph",
    "ProvenanceNode",
]
