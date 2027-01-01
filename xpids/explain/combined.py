"""Which events carry the surprisal of a calibrated combination of detectors.

The explanations in :mod:`xpids.explain.methods` take the FLASH-style
classifier apart. What an analyst is shown, however, is the surprisal of
:class:`~xpids.detectors.routed.RoutedDetector`, which adds token rarity and
the classifier on calibrated scales. :class:`CombinationExplainer` removes
one event at a time, rescores both components, and carries the results
through the same scales, so an event's *effect* is in the unit of the
reported score and has a part for each component.

The scales stay fixed, and so does the process's stratum: removing the fork
that created a process does not turn it into a process without a recorded
parent. An event that is not the process's own (for example one of its
parent's) can change the classifier's score only.

Not responsible for: fitting or calibrating the detector, or naming the
training data behind an event (see :mod:`xpids.report`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Dict, FrozenSet, List, Sequence, Tuple

import numpy as np

from xpids.detectors.baselines import TokenRarityDetector
from xpids.detectors.routed import RoutedDetector, process_strata
from xpids.explain.local_model import LocalEventModel
from xpids.graph import ProvenanceGraph


@dataclass(frozen=True)
class EventEvidence:
    """Effect of every event in a process's scope on its surprisal.

    ``events`` are indices into the graph's event list. ``effects`` is the
    fall in the surprisal when the event alone is removed; ``by_component``
    holds each component's own fall on its own scale. With several
    components the parts do not add up to ``effects``, because their sum is
    scaled once more. ``own`` marks events the process takes part in.
    """

    target: str
    surprisal: float
    events: Tuple[int, ...]
    effects: np.ndarray
    by_component: Dict[str, np.ndarray]
    own: Tuple[bool, ...]

    def ranked(self, own_only: bool = False) -> List[int]:
        """Columns by decreasing effect, earlier events first on ties."""
        columns = [c for c in range(len(self.events)) if self.own[c] or not own_only]
        return sorted(columns, key=lambda c: (-self.effects[c], c))

    def top(self, k: int, own_only: bool = False) -> List[int]:
        """Columns of up to ``k`` events whose removal lowers the surprisal, strongest first."""
        return [c for c in self.ranked(own_only)[:k] if self.effects[c] > 0]


class CombinationExplainer:
    """Event evidence for processes of one graph under one calibrated detector.

    ``rarity`` and ``classifier`` are the component names of the token-rarity
    detector and the FLASH-style classifier in ``detector``.
    """

    def __init__(
        self, detector: RoutedDetector, graph: ProvenanceGraph, rarity: str = "rarity", classifier: str = "flash"
    ) -> None:
        if set(detector.used_components()) != {rarity, classifier}:
            raise ValueError(f"expected components {rarity!r} and {classifier!r}, got {detector.used_components()}")
        self.detector = detector
        self.graph = graph
        self.rarity = rarity
        self.classifier = classifier
        self._strata = process_strata(graph)

    def component_scores(self, target: str, kept: Sequence[Collection[int]]) -> Dict[str, np.ndarray]:
        """Raw component scores of ``target`` with only the given columns of its scope, one row per set."""
        model = LocalEventModel(self.detector.fitted[self.classifier].detector, self.graph, target)
        return self._scores(model, kept)

    def evidence(self, target: str) -> EventEvidence:
        """Effect of each event in the scope of ``target``."""
        model = LocalEventModel(self.detector.fitted[self.classifier].detector, self.graph, target)
        everything = frozenset(range(model.events))
        scores = self._scores(model, [everything, *(everything - {c} for c in range(model.events))])
        total = self._surprisals(target, scores)
        scale = self.detector.scales[self._strata[target]]
        parts = {}
        for name in self.detector.routes[self._strata[target]]:
            values = np.array([scale.parts[name].surprisal(float(s)) for s in scores[name]])
            parts[name] = values[0] - values[1:]
        own = set(model.scope.own_events(self.graph))
        flags = tuple(index in own for index in model.scope.events)
        return EventEvidence(target, float(total[0]), model.scope.events, total[0] - total[1:], parts, flags)

    def necessity(self, target: str, removed: Sequence[FrozenSet[int]]) -> np.ndarray:
        """Fall in the surprisal of ``target`` without each given set of scope columns."""
        model = LocalEventModel(self.detector.fitted[self.classifier].detector, self.graph, target)
        everything = frozenset(range(model.events))
        total = self._surprisals(target, self._scores(model, [everything, *(everything - r for r in removed)]))
        return total[0] - total[1:]

    def _scores(self, model: LocalEventModel, kept: Sequence[Collection[int]]) -> Dict[str, np.ndarray]:
        reference: TokenRarityDetector = self.detector.fitted[self.rarity].detector
        return {
            self.rarity: rarity_without(model, reference, kept),
            self.classifier: model.scores_without_masking(kept),
        }

    def _surprisals(self, target: str, scores: Dict[str, np.ndarray]) -> np.ndarray:
        stratum = self._strata[target]
        names = self.detector.routes[stratum]
        rows = zip(*(scores[name] for name in names))
        return np.array([self.detector.scales[stratum].surprisal(dict(zip(names, map(float, row)))) for row in rows])


def rarity_without(
    model: LocalEventModel, reference: TokenRarityDetector, kept: Sequence[Collection[int]]
) -> np.ndarray:
    """Token-rarity score of the model's target with only the given scope columns; 0 without own events."""
    graph, target = model.graph, model.scope.target
    node_class = graph.nodes[target].node_type.class_index
    groups: Dict[int, FrozenSet[str]] = {}
    for column, index in enumerate(model.scope.events):
        event = graph.events[index]
        if target in (event.actor_id, event.object_id):
            groups[column] = frozenset(event.tokens())
    scores = np.zeros(len(kept))
    for row, columns in enumerate(kept):
        tokens = sorted(frozenset().union(*(groups[c] for c in columns if c in groups)))
        if tokens:
            scores[row] = sum(reference.surprisal(t, node_class) for t in tokens) / len(tokens)
    return scores
