"""Exact leave-group-out attribution for token rarity, from counts instead of refits.

:class:`~xpids.detectors.baselines.TokenRarityDetector` is fitted by counting
in how many training nodes of each type a token occurs. Removing a training
unit lowers some of those counts, and which ones can be read off the training
graph once: a node stops counting for a token when every event that brought
the token to that node belongs to the unit, and stops counting altogether
when all of its events do. :class:`TokenLedger` records these losses per unit,
after which the attribution of any score made of token surprisals is
arithmetic. The result equals
:func:`~xpids.attribution.loo.leave_group_out` up to rounding.

Two things become possible that refitting made expensive: attributing many
targets, and attributing *part* of a target, for example only the events that
an explanation names (:meth:`TokenLedger.document_deltas`).

Not responsible for: detectors other than token rarity, or executable units,
which remove events by name and can share processes.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Collection, Dict, List, Sequence, Set, Tuple

import numpy as np

from xpids.attribution.loo import AttributionMatrix
from xpids.attribution.units import TrainingUnit, UnitKind
from xpids.detectors.base import check_labels
from xpids.detectors.baselines import TokenRarityDetector
from xpids.graph import ProvenanceGraph

ClassToken = Tuple[int, str]


@dataclass(frozen=True)
class UnitLosses:
    """What the training counts lose with one unit: nodes per class, and nodes per class and token."""

    nodes: Counter
    tokens: Counter


class TokenLedger:
    """Token counts of a training window and each unit's share in them.

    ``detector`` is a token-rarity detector fitted on the whole window.
    """

    def __init__(
        self, graph: ProvenanceGraph, labels: Sequence[int], units: Sequence[TrainingUnit], alpha: float = 1.0
    ) -> None:
        check_labels(graph, labels)
        self.units = tuple(units)
        self.detector = TokenRarityDetector(alpha).fit(graph, labels)
        self.losses: List[UnitLosses] = _unit_losses(graph, labels, _unit_of_actor(units), len(units))

    def token_deltas(self, tokens: Sequence[str], node_class: int) -> np.ndarray:
        """Change in each token's surprisal without each unit, shape ``(units, tokens)``."""
        alpha, frequency = self.detector.alpha, self.detector.document_frequency[node_class]
        total = self.detector.type_counts[node_class]
        seen = np.array([frequency[t] for t in tokens], dtype=float)
        lost = np.array([[u.tokens[(node_class, t)] for t in tokens] for u in self.losses], dtype=float)
        lost = lost.reshape(len(self.losses), len(tokens))
        gone = np.array([u.nodes[node_class] for u in self.losses], dtype=float)[:, None]
        before = np.log((seen + alpha) / (total + 2 * alpha))
        return before - np.log((seen - lost + alpha) / (total - gone + 2 * alpha))

    def document_deltas(self, tokens: Collection[str], node_class: int) -> np.ndarray:
        """Change in the rarity score of a node that holds ``tokens``, one value per unit."""
        distinct = sorted(set(tokens))
        if not distinct:
            return np.zeros(len(self.units))
        return self.token_deltas(distinct, node_class).mean(axis=1)

    def attribution(self, test: ProvenanceGraph, targets: Sequence[str]) -> AttributionMatrix:
        """The matrix that refitting token rarity without each unit would give."""
        documents = test.node_tokens()
        missing = [t for t in targets if t not in documents]
        if missing:
            raise KeyError(f"targets take part in no event of the test graph: {missing[:3]}")
        baseline = self.detector.score_by_node(test)
        columns = [self.document_deltas(documents[t], test.nodes[t].node_type.class_index) for t in targets]
        deltas = np.stack(columns, axis=1) if columns else np.zeros((len(self.units), 0))
        return AttributionMatrix(
            tuple(u.unit_id for u in self.units),
            tuple(targets),
            np.array([baseline[t] for t in targets], dtype=float),
            deltas,
        )

    def holders(self, token: str, node_class: int) -> Dict[str, int]:
        """Units that lower the count of ``token`` when removed, with how many nodes each takes away."""
        return {
            unit.unit_id: loss.tokens[(node_class, token)]
            for unit, loss in zip(self.units, self.losses)
            if loss.tokens[(node_class, token)]
        }


def _unit_of_actor(units: Sequence[TrainingUnit]) -> Dict[str, int]:
    owner: Dict[str, int] = {}
    for row, unit in enumerate(units):
        if unit.kind is UnitKind.EXECUTABLE:
            raise ValueError("executable units remove events by name and are not supported")
        for process in unit.processes:
            if owner.setdefault(process, row) != row:
                raise ValueError(f"process {process} belongs to two units")
    return owner


def _unit_losses(
    graph: ProvenanceGraph, labels: Sequence[int], owner: Dict[str, int], units: int
) -> List[UnitLosses]:
    """Losses per unit; actors outside every unit keep the nodes and tokens they touch in place."""
    outside = -1
    holders: Dict[str, Dict[str, Set[int]]] = defaultdict(lambda: defaultdict(set))
    touching: Dict[str, Set[int]] = defaultdict(set)
    for event in graph.events:
        row = owner.get(event.actor_id, outside)
        for node in (event.actor_id, event.object_id):
            touching[node].add(row)
            for token in event.tokens():
                holders[node][token].add(row)
    losses = [UnitLosses(Counter(), Counter()) for _ in range(units)]
    for node, node_class in zip(graph.node_order(), labels):
        _record_sole(touching[node], losses, lambda loss, c=node_class: loss.nodes.update([c]))
        for token, rows in holders[node].items():
            _record_sole(rows, losses, lambda loss, key=(node_class, token): loss.tokens.update([key]))
    return losses


def _record_sole(rows: Set[int], losses: List[UnitLosses], record) -> None:
    """Call ``record`` on the one unit in ``rows``, if there is exactly one and it is removable."""
    if len(rows) == 1 and (row := next(iter(rows))) >= 0:
        record(losses[row])
