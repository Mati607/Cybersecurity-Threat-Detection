"""Cleaning a training window and measuring detection afterwards.

An attribution method that ranks the training data masking an attack is
useful to a defender only if removing that data improves detection of
attacks the ranking did not see. This module turns unit rankings into
cleaning plans (which units to drop at a given inspection budget), refits
the detector on the cleaned window, recalibrates its decision threshold on
the cleaned window alone, and evaluates it on any number of evaluation
windows with :mod:`xpids.evaluation`.

Two windows matter. The *incident* window holds the attacks whose scores the
ranking was computed from, so improvement there is partly circular. The
*held-out* window holds other benign sessions and other attacks; it is
generated separately and enters only the final evaluation.

Rankings of attribution methods need known attacks to explain. Two rankings
that do not are the references a defender could use without any incident:
the units' own held-out anomaly scores, and random removal.

Not responsible for: computing rankings (see :mod:`xpids.attribution`), or
deciding how many units to remove; budgets are fixed by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Dict, FrozenSet, List, Mapping, Sequence, Tuple

import numpy as np

from xpids.attribution.datamodels import remove_units
from xpids.attribution.removal import ranked_units
from xpids.attribution.units import TrainingUnit
from xpids.detectors.base import NodeDetector
from xpids.evaluation import DetectionReport, calibrate_threshold, evaluate_scores, template_roc_auc
from xpids.synth.generator import Benchmark

SeededFactory = Callable[[int], Callable[[], NodeDetector]]
WindowScores = Dict[str, List[Dict[str, float]]]
RANKING_FIELDS = ("process_roc_auc", "process_average_precision")


@dataclass(frozen=True)
class CleaningPlan:
    """The units one method removes at one budget; an empty ``removed`` means no cleaning."""

    method: str
    removed: Tuple[str, ...]

    @property
    def budget(self) -> int:
        """Number of units removed."""
        return len(self.removed)


def plan_from_scores(
    method: str, scores: Mapping[str, float], units: Sequence[TrainingUnit], budget: int
) -> CleaningPlan:
    """Remove the ``budget`` units with the highest ``scores`` (ties by unit order)."""
    if not 0 <= budget < len(units):
        raise ValueError(f"budget must lie between 0 and {len(units) - 1}, got {budget}")
    return CleaningPlan(method, tuple(ranked_units(scores, units)[:budget]))


def random_plans(method: str, units: Sequence[TrainingUnit], budget: int, draws: int, seed: int) -> List[CleaningPlan]:
    """``draws`` independent uniformly random removals of ``budget`` units."""
    if not 0 <= budget < len(units):
        raise ValueError(f"budget must lie between 0 and {len(units) - 1}, got {budget}")
    rng = np.random.default_rng(seed)
    ids = [u.unit_id for u in units]
    return [CleaningPlan(method, tuple(ids[i] for i in rng.permutation(len(ids))[:budget])) for _ in range(draws)]


@dataclass(frozen=True)
class RemovalComposition:
    """What a plan removed, against the planted ground truth.

    A unit holding both kinds of corruption counts as contaminated only, so
    the three unit counts add up to the plan's budget. ``event_fraction`` is
    the share of the window's events that the plan drops.
    """

    contaminated: int
    poisoned: int
    clean: int
    event_fraction: float

    def to_dict(self) -> Dict[str, float]:
        """Plain-dict form for JSON output."""
        return {
            "contaminated": float(self.contaminated),
            "poisoned": float(self.poisoned),
            "clean": float(self.clean),
            "event_fraction": self.event_fraction,
        }


def removal_composition(bench: Benchmark, units: Sequence[TrainingUnit], plan: CleaningPlan) -> RemovalComposition:
    """Count the contaminated, poisoned and clean units in ``plan`` and the events it drops."""
    chosen = [u for u in units if u.unit_id in set(plan.removed)]
    contaminated = bench.truth.contaminated_train_processes()
    poisoned = bench.truth.poisoned_train_processes()
    n_contaminated = sum(u.overlaps(contaminated) for u in chosen)
    n_poisoned = sum(u.overlaps(poisoned) and not u.overlaps(contaminated) for u in chosen)
    actors = {p for u in chosen for p in u.processes}
    dropped = sum(e.actor_id in actors for e in bench.train.events)
    return RemovalComposition(
        n_contaminated,
        n_poisoned,
        len(chosen) - n_contaminated - n_poisoned,
        dropped / len(bench.train.events),
    )


def cleaned_benchmark(bench: Benchmark, removed: Sequence[TrainingUnit]) -> Benchmark:
    """``bench`` with ``removed`` dropped from its training window.

    The ground truth is shared with ``bench``: its node identifiers and
    flipped labels stay valid, but the training chains' event indices refer
    to the original window.
    """
    return replace(bench, train=remove_units(bench.train, removed)) if removed else bench


@dataclass(frozen=True)
class CleaningEvaluation:
    """Detection after one removal, per classifier seed and evaluation window.

    ``reports[window][i]`` is the report of the refit with ``seeds[i]``,
    whose threshold was calibrated on the cleaned training window.
    """

    seeds: Tuple[int, ...]
    reports: Mapping[str, Tuple[DetectionReport, ...]]

    def mean(self, window: str, fields: Sequence[str]) -> Dict[str, float]:
        """Average over classifier seeds of the named report fields on one window."""
        rows = [r.to_dict() for r in self.reports[window]]
        return {f: float(np.mean([row[f] for row in rows])) for f in fields}

    def template_detection(self, window: str) -> Dict[str, float]:
        """Fraction of each attack template's chains detected on one window, averaged over classifier seeds."""
        rows = [r.detected_by_template for r in self.reports[window]]
        return {t: float(np.mean([row[t] for row in rows])) for t in rows[0]}


@dataclass
class CleaningEvaluator:
    """Refits a detector on cleaned windows and evaluates it on fixed evaluation windows.

    Threshold-free quality (:meth:`ranking`, :meth:`by_template`) costs one
    fit per classifier seed. :meth:`evaluate` also needs a decision
    threshold and costs ``folds`` further fits per seed: the threshold is
    recomputed out of fold on the cleaned window, so that the whole
    procedure a defender would follow is evaluated. Different methods often
    remove the same units, so fits are kept by the set of removed units;
    ``fits`` counts the ones actually run.

    Not responsible for: choosing what to remove.
    """

    seeded_factory: SeededFactory
    seeds: Sequence[int]
    bench: Benchmark
    units: Sequence[TrainingUnit]
    windows: Mapping[str, Benchmark]
    folds: int = 5
    quantile: float = 0.95
    fold_seed: int = 0
    fits: int = field(default=0, init=False)
    _scores: Dict[FrozenSet[str], WindowScores] = field(default_factory=dict, init=False, repr=False)
    _thresholds: Dict[FrozenSet[str], List[float]] = field(default_factory=dict, init=False, repr=False)

    def scores(self, plan: CleaningPlan) -> WindowScores:
        """Test-node scores after removing ``plan``'s units: one dictionary per classifier seed, for every window."""
        key = self._key(plan)
        if key not in self._scores:
            cleaned = self._cleaned(key)
            labels = cleaned.observed_train_labels()
            detectors = [self.seeded_factory(seed)().fit(cleaned.train, labels) for seed in self.seeds]
            self.fits += len(self.seeds)
            self._scores[key] = {n: [d.score_by_node(w.test) for d in detectors] for n, w in self.windows.items()}
        return self._scores[key]

    def thresholds(self, plan: CleaningPlan) -> List[float]:
        """Decision threshold per classifier seed, from out-of-fold scores on the cleaned training window."""
        key = self._key(plan)
        if key not in self._thresholds:
            cleaned = self._cleaned(key)
            self._thresholds[key] = [
                calibrate_threshold(self.seeded_factory(seed), cleaned, self.folds, self.quantile, self.fold_seed)
                for seed in self.seeds
            ]
            self.fits += self.folds * len(self.seeds)
        return self._thresholds[key]

    def evaluate(self, plan: CleaningPlan) -> CleaningEvaluation:
        """Detection reports on every window at the recalibrated thresholds."""
        thresholds = self.thresholds(plan)
        reports = {
            name: tuple(
                evaluate_scores(plan.method, self.windows[name], scores, threshold)
                for scores, threshold in zip(rows, thresholds)
            )
            for name, rows in self.scores(plan).items()
        }
        return CleaningEvaluation(tuple(self.seeds), reports)

    def ranking(self, plan: CleaningPlan, window: str) -> Dict[str, float]:
        """Threshold-free process-level quality on ``window``, averaged over classifier seeds."""
        bench = self.windows[window]
        reports = [evaluate_scores(plan.method, bench, s, float("inf")).to_dict() for s in self.scores(plan)[window]]
        return {f: float(np.mean([r[f] for r in reports])) for f in RANKING_FIELDS}

    def by_template(self, plan: CleaningPlan, window: str) -> Dict[str, float]:
        """ROC AUC of each attack template on ``window``, averaged over classifier seeds."""
        rows = [template_roc_auc(self.windows[window], s) for s in self.scores(plan)[window]]
        return {t: float(np.mean([r[t] for r in rows])) for t in rows[0]}

    def _key(self, plan: CleaningPlan) -> FrozenSet[str]:
        key = frozenset(plan.removed)
        unknown = key - {u.unit_id for u in self.units}
        if unknown:
            raise KeyError(f"units not in the training window: {sorted(unknown)[:3]}")
        return key

    def _cleaned(self, key: FrozenSet[str]) -> Benchmark:
        return cleaned_benchmark(self.bench, [u for u in self.units if u.unit_id in key])
