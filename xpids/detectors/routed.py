"""Different scores for processes with and without a recorded parent, on one scale.

A detector whose score is uninformative for processes without a recorded
parent (*roots*) can be replaced for those processes only, but then the two
groups' scores have different units. :class:`TailScale` puts them on a common
one: the surprisal ``-log p`` of a score, where ``p`` is the fraction of
training processes of the same group that score at least as high. Training
scores are cross-fitted, so they come from detectors that did not see the
process. On this scale a decision threshold needs no further calibration:
``-log(0.05)`` flags about 5% of the training processes of each group.

The empirical ``p`` has the form of a conformal p-value. Its usual guarantee
does not carry over exactly: the training processes are scored by detectors
fitted without their fold, new processes by one fitted on the whole window.

Attack activity in the training window ends up in the training scores too. A
:class:`~xpids.detectors.reference.ReferenceRule` can drop suspicious scores
before a scale is fitted; the detectors themselves are not refitted.

Putting each group on its own scale discards what group membership alone
says about a process. If attacks fork more often than benign programs do,
that information is lost. A small group also gives its scale few scores to
rest on. :attr:`ScaleScope.WINDOW` avoids both by fitting every scale on all
training processes; the false-alarm rate is then controlled over the window
and no longer within each group.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from enum import Enum
from itertools import compress
from typing import AbstractSet, Dict, List, Mapping, Optional, Sequence, Tuple

from xpids.detectors.base import NodeDetector, check_labels
from xpids.detectors.crossfit import DetectorFactory, cross_fitted_scores
from xpids.detectors.reference import KEEP_ALL, ReferenceRule
from xpids.graph import ProvenanceGraph


class Stratum(Enum):
    """Whether a window records the creation of a process."""

    FORKED = "forked"
    ROOT = "root"


def process_strata(graph: ProvenanceGraph) -> Dict[str, Stratum]:
    """The stratum of every process that takes part in an event of ``graph``, in node order."""
    created = {e.object_id for e in graph.events}
    return {
        u: Stratum.FORKED if u in created else Stratum.ROOT
        for u in graph.node_order()
        if graph.nodes[u].is_process()
    }


class ScaleScope(Enum):
    """Which training processes a stratum's scales are fitted on.

    ``STRATUM`` uses the processes of the same stratum, ``WINDOW`` all of them.
    """

    STRATUM = "stratum"
    WINDOW = "window"

    def members(self, strata: Mapping[str, Stratum], stratum: Stratum) -> List[str]:
        """The processes behind ``stratum``'s scales, in node order."""
        return [u for u, s in strata.items() if self is ScaleScope.WINDOW or s is stratum]


class TailModel(Enum):
    """How :class:`TailScale` ranks scores above most of its reference.

    ``EMPIRICAL`` uses the reference counts everywhere, so all scores above
    the largest reference tie. ``EXPONENTIAL`` replaces the counts above the
    upper-tail start by an exponential fitted to the reference excesses.
    """

    EMPIRICAL = "empirical"
    EXPONENTIAL = "exponential"


@dataclass(frozen=True)
class TailScale:
    """Maps a score to ``-log p`` against a sorted reference sample.

    Up to ``tail_start``, ``p = (1 + #{reference >= score}) / (n + 1)``. Above
    it, with a positive ``mean_excess``, ``p`` decays from its value at
    ``tail_start`` as ``exp(-(score - tail_start) / mean_excess)``. The map
    never reverses the order of two scores.
    """

    reference: Tuple[float, ...]
    tail_start: float = math.inf
    mean_excess: float = 0.0

    @classmethod
    def fit(cls, scores: Sequence[float], model: TailModel, tail_fraction: float = 0.2) -> "TailScale":
        """Scale for ``scores``; the exponential starts at their ``1 - tail_fraction`` upper quantile."""
        if not scores:
            raise ValueError("no reference scores")
        if not 0.0 < tail_fraction < 1.0:
            raise ValueError("tail_fraction must be in (0, 1)")
        ordered = tuple(sorted(scores))
        if model is TailModel.EMPIRICAL:
            return cls(ordered)
        start = ordered[max(1, math.ceil((1.0 - tail_fraction) * len(ordered))) - 1]
        excesses = [s - start for s in ordered if s > start]
        if not excesses:
            return cls(ordered)
        return cls(ordered, start, math.fsum(excesses) / len(excesses))

    def surprisal(self, score: float) -> float:
        """``-log p`` of ``score``; higher is more unusual."""
        if score > self.tail_start:
            return self._empirical(self.tail_start) + (score - self.tail_start) / self.mean_excess
        return self._empirical(score)

    def flagging_score(self, surprisal: float) -> float:
        """The score above which every score exceeds ``surprisal``; infinite if none does.

        A stretched tail shows here: the more extreme the reference scores
        above the tail start, the higher the score needed to be flagged.
        """
        if surprisal < 0:
            raise ValueError("surprisal must not be negative")
        if math.isfinite(self.tail_start) and surprisal >= self._empirical(self.tail_start):
            return self.tail_start + self.mean_excess * (surprisal - self._empirical(self.tail_start))
        if surprisal >= self._empirical(math.inf):
            return math.inf
        return max(s for s in self.reference if self._empirical(s) <= surprisal)

    def _empirical(self, score: float) -> float:
        count = len(self.reference)
        at_least = count - bisect.bisect_left(self.reference, score)
        return -math.log((1 + at_least) / (count + 1))


@dataclass(frozen=True)
class CrossFitted:
    """A detector fitted on a training window and the window's own cross-fitted process scores."""

    detector: NodeDetector
    training_scores: Dict[str, float]

    @classmethod
    def fit(
        cls, factory: DetectorFactory, graph: ProvenanceGraph, labels: Sequence[int], folds: int = 5, seed: int = 0
    ) -> "CrossFitted":
        """Cross-fit ``factory`` on ``graph`` and fit it once more on the whole window."""
        scores = cross_fitted_scores(factory, graph, labels, folds, seed)
        return cls(factory().fit(graph, labels), scores)


@dataclass(frozen=True)
class RouteScale:
    """Scales of one stratum: one per component, and one for the sum when there are several.

    ``kept`` says which of the aligned training scores the final scale (the
    only one, or the one for the sum) was fitted on.
    """

    parts: Dict[str, TailScale]
    total: Optional[TailScale]
    kept: Tuple[bool, ...]

    @classmethod
    def fit(
        cls, scores: Mapping[str, Sequence[float]], model: TailModel, rule: ReferenceRule = KEEP_ALL
    ) -> "RouteScale":
        """Scales from each component's aligned training scores.

        ``rule`` is applied to every component's scores and again to all sums,
        so a process dropped from one component still counts for the others.
        """
        keeps = {name: rule.keep(values) for name, values in scores.items()}
        parts = {name: TailScale.fit(list(compress(values, keeps[name])), model) for name, values in scores.items()}
        if len(parts) == 1:
            return cls(parts, None, tuple(*keeps.values()))
        sums = [
            math.fsum(parts[name].surprisal(s) for name, s in zip(scores, row)) for row in zip(*scores.values())
        ]
        kept = rule.keep(sums)
        return cls(parts, TailScale.fit(list(compress(sums, kept)), model), tuple(kept))

    @property
    def final(self) -> TailScale:
        """The scale that produces the reported surprisal."""
        return self.total if self.total is not None else next(iter(self.parts.values()))

    def surprisal(self, scores: Mapping[str, float]) -> float:
        """Surprisal of one process from its component scores."""
        combined = math.fsum(scale.surprisal(scores[name]) for name, scale in self.parts.items())
        return combined if self.total is None else self.total.surprisal(combined)


class RoutedDetector(NodeDetector):
    """Scores each process with the components routed to its stratum, as a surprisal.

    ``routes`` names the components used for each stratum. With several, their
    surprisals are added and the sum is scaled again, so that every stratum
    ends on the same scale. ``scope`` and ``rule`` choose the training
    scores that scales are fitted on. Files and flows score 0, so node-level metrics over all
    types are not meaningful for this detector.

    After calibration, ``references`` holds the training processes behind each
    stratum's final scale.

    Not responsible for: choosing the routes, or calibrating a stratum that
    has no training process (``fit`` raises).
    """

    def __init__(
        self,
        components: Mapping[str, DetectorFactory],
        routes: Mapping[Stratum, Sequence[str]],
        tail: TailModel = TailModel.EXPONENTIAL,
        folds: int = 5,
        seed: int = 0,
        name: str = "routed",
        rule: ReferenceRule = KEEP_ALL,
        scope: ScaleScope = ScaleScope.STRATUM,
    ) -> None:
        if set(routes) != set(Stratum) or not all(routes.values()):
            raise ValueError("every stratum needs at least one component")
        self.components = dict(components)
        self.routes = {stratum: tuple(names) for stratum, names in routes.items()}
        self.tail = tail
        self.folds = folds
        self.seed = seed
        self.name = name
        self.rule = rule
        self.scope = scope
        self.fitted: Dict[str, CrossFitted] = {}
        self.scales: Dict[Stratum, RouteScale] = {}
        self.references: Dict[Stratum, Tuple[str, ...]] = {}
        self.training_strata: Dict[str, Stratum] = {}

    def used_components(self) -> List[str]:
        """Names of the components that some route needs, without repeats."""
        return list(dict.fromkeys(name for names in self.routes.values() for name in names))

    def fit(self, graph: ProvenanceGraph, labels: Sequence[int]) -> "RoutedDetector":
        check_labels(graph, labels)
        fitted = {
            name: CrossFitted.fit(self.components[name], graph, labels, self.folds, self.seed)
            for name in self.used_components()
        }
        return self.calibrate(fitted, graph)

    def calibrate(
        self, fitted: Mapping[str, CrossFitted], graph: ProvenanceGraph, excluded: AbstractSet[str] = frozenset()
    ) -> "RoutedDetector":
        """Use components already cross-fitted on ``graph`` and fit only the scales.

        Processes in ``excluded`` do not enter any scale. Passing the planted
        contamination gives the scale an analyst with perfect knowledge would
        fit, while the components stay fitted on the contaminated window.
        """
        self.fitted = {name: fitted[name] for name in self.used_components()}
        self.training_strata = strata = process_strata(graph)
        for stratum, names in self.routes.items():
            members = [u for u in self.scope.members(strata, stratum) if u not in excluded]
            if not members:
                raise ValueError(f"the training window has no {stratum.value} process")
            scores = {name: [self.fitted[name].training_scores[u] for u in members] for name in names}
            self.scales[stratum] = RouteScale.fit(scores, self.tail, self.rule)
            self.references[stratum] = tuple(compress(members, self.scales[stratum].kept))
        return self

    def training_surprisals(self) -> Dict[str, float]:
        """Surprisal of every training process, from its cross-fitted component scores.

        Processes left out of the scales are included. The detectors behind a
        process's scores did not see it, but its own score is part of the
        scale it is measured on, so the values serve to rank training
        processes and are not p-values.
        """
        return {
            u: self.scales[s].surprisal({name: self.fitted[name].training_scores[u] for name in self.routes[s]})
            for u, s in self.training_strata.items()
        }

    def score(self, graph: ProvenanceGraph) -> List[float]:
        by_component = {name: part.detector.score_by_node(graph) for name, part in self.fitted.items()}
        strata = process_strata(graph)
        return [
            self.scales[strata[u]].surprisal({name: by_component[name][u] for name in self.routes[strata[u]]})
            if u in strata
            else 0.0
            for u in graph.node_order()
        ]
