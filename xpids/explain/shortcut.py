"""Whether a node-type classifier reads "no incoming message" as "process".

In the notebooks' directed graphs every file and network flow is the object
of some event and therefore receives a message, while a process receives one
only if its creation was recorded. Among training nodes, receiving nothing
thus identifies a process with certainty, and a classifier can use that
instead of what the node's tokens say. Relying on a cue that holds in the
training data but is unrelated to the intended task is known as shortcut
learning (Geirhos et al., arXiv:2004.07780).

:class:`MessageShortcut` tests for it directly: it withholds the messages of
files and flows, whose tokens stay the same, and counts how many the
classifier then calls processes. If the classifier relied on tokens, that
fraction would stay near its value with messages.

Not responsible for: detection quality on processes (see
:class:`xpids.explain.creation.StratifiedAuc`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np

from xpids.detectors.flash import FlashDetector, GraphTensors
from xpids.graph import NodeType, ProvenanceGraph


@dataclass(frozen=True)
class MessageShortcut:
    """Fractions of files and flows classified as processes, with and without their messages.

    ``files_without`` and ``flows_without`` are measured with every edge
    withheld. A node that receives no message depends only on its own
    features, so this gives each node the same output as withholding its own
    messages alone. A fraction is NaN when the graph has no node of the type.
    """

    files_with: float
    files_without: float
    flows_with: float
    flows_without: float

    @classmethod
    def of(cls, detector: FlashDetector, graph: ProvenanceGraph) -> "MessageShortcut":
        """Measure ``detector`` on the files and flows of ``graph``."""
        data = detector.tensors(graph)
        types = np.asarray(graph.class_labels())
        with_messages = detector.classify(data).argmax(axis=1)
        without = detector.classify(GraphTensors(data.features, [], [])).argmax(axis=1)

        def fraction(predicted: np.ndarray, node_type: NodeType) -> float:
            members = predicted[types == node_type.class_index]
            return float(np.mean(members == NodeType.PROCESS.class_index)) if len(members) else float("nan")

        return cls(
            files_with=fraction(with_messages, NodeType.FILE),
            files_without=fraction(without, NodeType.FILE),
            flows_with=fraction(with_messages, NodeType.NETFLOW),
            flows_without=fraction(without, NodeType.NETFLOW),
        )

    def to_dict(self) -> Dict[str, float]:
        """Plain-dict form for JSON output."""
        return asdict(self)
