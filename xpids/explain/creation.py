"""How much of a process's anomaly score comes from the event that created it.

In the notebooks' directed graphs a process receives messages only along the
forks that created it, and a process whose creation was not recorded (a
*root* of the window) receives none, whereas files and network flows always
receive at least one. :func:`creation_effect` splits the influence of the
creation event into its message and its tokens and compares it with the
influence of everything else the process did as part of an attack.

:func:`score_floor` gives the lowest anomaly score that a classifier with an
L2-normalised output can produce. A process at the floor is classified as a
process as confidently as the architecture allows, and processes that share
the floor are ranked only by how closely they approach it.

Not responsible for: detectors with symmetric messages, where every event of
a process delivers a message.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import AbstractSet, Dict, List, Sequence, Set

import numpy as np

from xpids.evaluation import roc_auc
from xpids.explain.local_model import LocalEventModel
from xpids.graph import ProvenanceGraph


def forked_processes(graph: ProvenanceGraph) -> Set[str]:
    """Processes that are the object of at least one event, which for processes means they were forked."""
    return {e.object_id for e in graph.events if graph.nodes[e.object_id].is_process()}


@dataclass(frozen=True)
class CreationEffect:
    """Falls in one process's anomaly score after different removals.

    ``event`` removes its creation event or events, ``message`` only the
    message they deliver and ``tokens`` only their tokens. ``other_steps``
    removes all of the process's own attack steps except its creation, and
    ``other_step_count`` is their number. ``all_but_creation`` removes every
    event of the scope except the creation, so a small or negative value
    means that the creation event alone keeps the score up. The first four
    falls are zero when there is nothing to remove.
    """

    score: float
    event: float
    message: float
    tokens: float
    other_steps: float
    all_but_creation: float
    other_step_count: int

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return asdict(self)


def creation_effect(model: LocalEventModel, steps: AbstractSet[int]) -> CreationEffect:
    """Effects for the model's target; ``steps`` are the graph's attack-step event indices.

    Uses deletion weights, so tokens after a removed event keep their
    original positions.
    """
    if model.scope.symmetric:
        raise ValueError("creation effects are defined for directed message passing only")
    graph, target = model.graph, model.scope.target
    created = [i for i, e in enumerate(model.scope.events) if graph.events[e].object_id == target]
    own = set(model.scope.own_events(graph))
    others = [i for i, e in enumerate(model.scope.events) if e in own and e in steps and i not in created]
    keep, without_creation, without_steps = np.ones((3, model.events))
    without_creation[created] = 0.0
    without_steps[others] = 0.0
    only_creation = 1.0 - without_creation
    tokens = np.stack([keep, without_creation, keep, without_creation, without_steps, only_creation])
    messages = np.stack([keep, without_creation, without_creation, keep, without_steps, only_creation])
    values = model.anomaly(model.forward(tokens, messages))
    falls = (values[0] - values[1:]).tolist()
    return CreationEffect(float(values[0]), *falls, other_step_count=len(others))


def score_floor(classes: int = 3) -> float:
    """Lowest ``1 - P(true type)`` of a softmax over an L2-normalised output of ``classes`` values.

    Among unit vectors, the probability of one class is largest for the
    normalised centred indicator of that class, with entries
    ``sqrt((c - 1) / c)`` and ``-1 / sqrt(c (c - 1))``.
    """
    own = math.exp(math.sqrt((classes - 1) / classes))
    other = math.exp(-1.0 / math.sqrt(classes * (classes - 1)))
    return 1.0 - own / (own + (classes - 1) * other)


@dataclass(frozen=True)
class StratifiedAuc:
    """Process ROC AUC over all processes, within forked and within root processes, and of being forked itself.

    ``forked_indicator`` scores a process 1 if it was forked and 0
    otherwise; it uses no detector. Values are NaN where a stratum lacks
    malicious or benign processes.
    """

    overall: float
    within_forked: float
    within_root: float
    forked_indicator: float

    @classmethod
    def of(cls, scores: Dict[str, float], malicious: AbstractSet[str], forked: AbstractSet[str]) -> "StratifiedAuc":
        """Compare process ``scores`` (keyed by UUID) with the ground truth in each stratum."""
        processes = list(scores)

        def auc(members: Sequence[str]) -> float:
            return roc_auc([scores[u] for u in members], [int(u in malicious) for u in members])

        return cls(
            overall=auc(processes),
            within_forked=auc([u for u in processes if u in forked]),
            within_root=auc([u for u in processes if u not in forked]),
            forked_indicator=roc_auc([float(u in forked) for u in processes], [int(u in malicious) for u in processes]),
        )

    def to_dict(self) -> Dict[str, float]:
        """Plain-dict form for JSON output."""
        return asdict(self)


def stratum_means(
    values: Dict[str, float], malicious: AbstractSet[str], forked: AbstractSet[str]
) -> Dict[str, Dict[str, float]]:
    """Mean of ``values`` and process count for every combination of malicious or benign and forked or root."""
    groups: Dict[str, List[float]] = {
        f"{label}_{origin}": [] for label in ("malicious", "benign") for origin in ("forked", "root")
    }
    for uuid, value in values.items():
        label = "malicious" if uuid in malicious else "benign"
        groups[f"{label}_{'forked' if uuid in forked else 'root'}"].append(value)
    return {
        name: {"mean": math.fsum(group) / len(group) if group else math.nan, "count": len(group)}
        for name, group in groups.items()
    }
