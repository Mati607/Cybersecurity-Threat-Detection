"""Can the calibrated combination of token rarity and the classifier clean its own training window?

``experiments.contamination_tolerance`` left a gap: the combination loses
average precision because its parts are fitted on attack activity, and only
the ground truth said which training processes those were. This experiment
removes training process trees chosen by several rankings, refits everything
(token embedding, both components, scales), and measures detection on a
held-out window with other attacks.

Rankings (``ranking`` of a ``[removals.*]`` table):

* ``own``: a tree's highest surprisal under the combination, from detectors
  not fitted on the process. Needs no known attack. With ``per_round`` below
  the budget the trees are removed in rounds with a refit after each
  (:mod:`xpids.self_cleaning`);
* ``rarity`` and ``classifier``: the same with one component's scores;
* ``attribution``: how much removing a tree raises the combination's surprisal
  of the malicious processes of an *incident* window, which are assumed known
  (:mod:`xpids.attribution.calibrated`): exact refits for token rarity,
  Gauss-Newton influence for the classifier;
* ``attribution_rarity`` and ``attribution_classifier``: one component's part;
* ``random``, and ``planted``, which removes the planted contamination and is
  a reference, not a method.

Every refitted window is scored twice, by the combination and by token rarity
alone, so conditions are called ``<removal>/combination`` and
``<removal>/rarity``. Values are averaged over classifier seeds first;
summaries and tests are over benchmark seeds. All results are on the
synthetic benchmark.

Run: ``python -m experiments.combination_cleaning --config configs/combination_cleaning.toml``
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import tomllib
from enum import Enum
from functools import cached_property
from pathlib import Path
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from experiments.contamination_tolerance import (
    FittedWindow,
    TolerantCondition,
    fit_windows,
    select_condition,
)
from experiments.event_explanations import json_ready, mean_rows
from experiments.root_processes import Rows, ranking_rows, summarise_parts
from experiments.routed_detector import detection_row, run_tests, write_table
from experiments.training_window_cleaning import held_out_window
from xpids.attribution import (
    AttributionMatrix,
    Curvature,
    TrainingUnit,
    UnitKind,
    labels_from,
    leave_group_out,
    ranking_quality,
    training_units,
    units_containing,
    units_from_process_scores,
    whole_classifier_influence,
)
from xpids.attribution.calibrated import calibrated_attribution
from xpids.attribution.tracin import GraphInputs
from xpids.attribution.whole_classifier import curvature_system
from xpids.cleaning import CleaningPlan, cleaned_benchmark, random_plans, removal_composition
from xpids.detectors import Stratum, TokenRarityDetector, process_strata
from xpids.results import RunRecorder
from xpids.self_cleaning import clean_in_rounds
from xpids.stopping import removal_quality
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.truth import Split

RARITY, FLASH = "rarity", "flash"
COMBINATION = TolerantCondition.from_table(
    "combination", {"root": [RARITY, FLASH], "forked": [RARITY, FLASH], "scope": "window"}
)
DETECTORS = (COMBINATION, TolerantCondition.from_table(RARITY, {"raw": RARITY}))
UnitScores = Dict[str, float]


class Ranking(Enum):
    """Where a removal's choice of trees comes from."""

    OWN = "own"
    RARITY = "rarity"
    CLASSIFIER = "classifier"
    ATTRIBUTION = "attribution"
    ATTRIBUTION_RARITY = "attribution_rarity"
    ATTRIBUTION_CLASSIFIER = "attribution_classifier"
    RANDOM = "random"
    PLANTED = "planted"


SELF_RANKINGS = (Ranking.OWN, Ranking.RARITY, Ranking.CLASSIFIER)
ATTRIBUTION_RANKINGS = (Ranking.ATTRIBUTION, Ranking.ATTRIBUTION_RARITY, Ranking.ATTRIBUTION_CLASSIFIER)


@dataclasses.dataclass(frozen=True)
class Removal:
    """One way of cleaning, from a ``[removals.*]`` table; ``settings`` limits where it is evaluated."""

    name: str
    ranking: Ranking
    budget: int = 0
    per_round: Optional[int] = None
    settings: Optional[Tuple[str, ...]] = None

    @classmethod
    def from_table(cls, name: str, table: Mapping) -> "Removal":
        """Parse a TOML table, rejecting rounds for rankings that a refit does not change."""
        settings = tuple(table["settings"]) if "settings" in table else None
        removal = cls(name, Ranking(table["ranking"]), table.get("budget", 0), table.get("per_round"), settings)
        if removal.per_round is not None and removal.ranking not in SELF_RANKINGS:
            raise ValueError(f"removal {name!r}: only a detector's own scores are recomputed in rounds")
        return removal

    def applies_to(self, setting: str) -> bool:
        """Whether the removal is evaluated in ``setting``."""
        return self.settings is None or setting in self.settings


class CleaningStudy:
    """One benchmark: its units, every ranking of them, and the refits after removals.

    Refits are kept by the set of removed trees, because rounds and different
    rankings often reach the same set.

    Not responsible for: aggregating over benchmark seeds.
    """

    def __init__(self, bench: Benchmark, held_out: Benchmark, spec: Dict) -> None:
        self.bench = bench
        self.held_out = held_out
        self.spec = spec
        self.units: List[TrainingUnit] = training_units(bench.train, UnitKind.PROCESS_TREE)
        self.contaminated = units_containing(self.units, bench.truth.contaminated_train_processes())
        self._windows: Dict[FrozenSet[str], List[FittedWindow]] = {}

    @property
    def seed(self) -> int:
        """The benchmark seed."""
        return self.bench.config.seed

    def windows(self, removed: FrozenSet[str] = frozenset()) -> List[FittedWindow]:
        """Everything refitted on the window without ``removed``, once per classifier seed."""
        if removed not in self._windows:
            cleaned = cleaned_benchmark(self.bench, [u for u in self.units if u.unit_id in removed])
            self._windows[removed] = fit_windows(cleaned, self.seed, self.spec)
        return self._windows[removed]

    def self_scores(self, ranking: Ranking, removed: FrozenSet[str] = frozenset()) -> UnitScores:
        """Each remaining tree's highest cross-fitted process score, averaged over classifier seeds beforehand."""
        remaining = [u for u in self.units if u.unit_id not in removed]
        scores = mean_rows([process_scores(ranking, w) for w in self.windows(removed)])
        return units_from_process_scores(remaining, scores)

    @cached_property
    def attributions(self) -> Dict[Ranking, UnitScores]:
        """The attribution rankings from the incident's malicious processes, averaged over classifier seeds."""
        targets = sorted(self.bench.truth.malicious_processes(Split.TEST))
        observed = self.bench.observed_train_labels()
        labels = labels_from(dict(zip(self.bench.train.node_order(), observed)))
        rarity = leave_group_out(
            TokenRarityDetector, self.bench.train, labels, self.bench.test, targets, self.units
        )
        rows: Dict[Ranking, List[UnitScores]] = {r: [] for r in ATTRIBUTION_RANKINGS}
        for window in self.windows():
            flash = classifier_attribution(window, targets, self.units, self.spec["gauss_newton_damping"])
            combined = calibrated_attribution(
                COMBINATION.calibrated(window), self.bench.test, {RARITY: rarity, FLASH: flash}
            )
            for ranking, matrix in zip(ATTRIBUTION_RANKINGS, (combined, rarity, flash)):
                rows[ranking].append(matrix.unit_scores())
        return {ranking: mean_rows(scores) for ranking, scores in rows.items()}

    def plan(self, removal: Removal) -> CleaningPlan:
        """The trees that ``removal`` drops."""
        match removal.ranking:
            case Ranking.PLANTED:
                return CleaningPlan(removal.name, tuple(sorted(self.contaminated)))
            case Ranking.RANDOM:
                return random_plans(removal.name, self.units, removal.budget, 1, self.seed)[0]
            case Ranking.OWN | Ranking.RARITY | Ranking.CLASSIFIER:
                per_round = removal.per_round or max(removal.budget, 1)
                rounds = clean_in_rounds(
                    self.units, lambda gone: self.self_scores(removal.ranking, gone), removal.budget, per_round
                )
                return rounds.plan(removal.name)
            case _:
                scores = self.attributions[removal.ranking]
                return clean_in_rounds(
                    self.units, lambda gone: scores, removal.budget, max(removal.budget, 1)
                ).plan(removal.name)

    def evaluate(self, plan: CleaningPlan) -> Dict[str, Rows]:
        """Held-out quality and detection of both detectors after ``plan``, and what the plan removed."""
        windows = self.windows(frozenset(plan.removed))
        composition = removal_composition(self.bench, self.units, plan).to_dict()
        removal = {**removal_quality(set(plan.removed), self.contaminated).to_dict(), **composition}
        rows = {}
        for detector in DETECTORS:
            per_seed = [held_out_rows(detector, w, self.held_out, self.spec["quantile"]) for w in windows]
            rows[f"{plan.method}/{detector.name}"] = {
                **{part: mean_rows([r[part] for r in per_seed]) for part in per_seed[0]},
                "removal": {k: float(v) for k, v in removal.items()},
            }
        return rows

    def ranking_rows(self) -> Dict[str, Dict[str, float]]:
        """How well each ranking of the uncleaned window puts the contaminated trees first."""
        order = [u.unit_id for u in self.units]
        scores = {**{r: self.self_scores(r) for r in SELF_RANKINGS}, **self.attributions}
        return {
            r.value: {k: float(v) for k, v in ranking_quality(s, self.contaminated, order).to_dict().items()}
            for r, s in scores.items()
        }


def process_scores(ranking: Ranking, window: FittedWindow) -> Dict[str, float]:
    """Cross-fitted training-process scores behind one of :data:`SELF_RANKINGS`."""
    match ranking:
        case Ranking.OWN:
            return COMBINATION.calibrated(window).training_surprisals()
        case Ranking.RARITY:
            return window.fitted[RARITY].training_scores
        case Ranking.CLASSIFIER:
            return window.fitted[FLASH].training_scores
        case _:
            raise ValueError(f"{ranking.value} does not come from a detector's own scores")


def classifier_attribution(
    window: FittedWindow, targets: Sequence[str], units: Sequence[TrainingUnit], damping: float
) -> AttributionMatrix:
    """Gauss-Newton influence of every unit on the classifier's scores of ``targets``."""
    bench, detector = window.bench, window.fitted[FLASH].detector
    observed = bench.observed_train_labels()
    inputs = GraphInputs.of(detector, bench.train, observed)
    system = curvature_system(detector.classifier, inputs, [Curvature.GAUSS_NEWTON])
    estimates = whole_classifier_influence(
        detector, bench.train, observed, bench.test, targets, units, system, [damping]
    )
    return estimates[(Curvature.GAUSS_NEWTON, damping)]


def held_out_rows(detector: TolerantCondition, window: FittedWindow, held_out: Benchmark, quantile: float) -> Rows:
    """Ranking and detection on ``held_out``; scales and threshold come from ``window``'s training data."""
    by_node, threshold = detector.score_graph(window, held_out.test, quantile)
    forked = {u for u, s in process_strata(held_out.test).items() if s is Stratum.FORKED}
    return {**ranking_rows(held_out, by_node, forked), **detection_row(held_out, by_node, threshold)}


def run_seed(seed: int, setting: str, spec: Dict, removals: Sequence[Removal]) -> Dict:
    """Every removal on one benchmark, and the quality of the rankings when there is contamination to find."""
    config = BenchmarkConfig(seed=seed, **{**spec["base"], **spec["settings"][setting]})
    study = CleaningStudy(generate_benchmark(config), held_out_window(config, spec["held_out"]), spec)
    conditions: Dict[str, Rows] = {}
    removed = {}
    for removal in (r for r in removals if r.applies_to(setting)):
        plan = study.plan(removal)
        removed[removal.name] = list(plan.removed)
        conditions.update(study.evaluate(plan))
    result = {"seed": seed, "units": len(study.units), "contaminated_units": sorted(study.contaminated)}
    result.update(removed=removed, conditions=conditions)
    if study.contaminated and spec.get("compare_rankings", False):
        result["rankings"] = study.ranking_rows()
    return result


def summarise_setting(per_seed: Sequence[Dict]) -> Dict[str, Dict]:
    """Mean and spread over seeds for every condition, and for every ranking as ``ranking:<name>``."""
    first = per_seed[0]
    summary = {c: summarise_parts([s["conditions"][c] for s in per_seed]) for c in first["conditions"]}
    for name in first.get("rankings", {}):
        summary[f"ranking:{name}"] = summarise_parts([{"trees": s["rankings"][name]} for s in per_seed])
    return summary


def run(config_path: Path) -> Path:
    """Run every setting and seed in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    removals = [Removal.from_table(name, table) for name, table in spec["removals"].items()]
    settings = {
        name: [run_seed(seed, name, spec, removals) for seed in spec["seeds"]] for name in spec["settings"]
    }
    summary = {name: summarise_setting(per_seed) for name, per_seed in settings.items()}
    metrics = {"per_seed": settings, "summary": summary, "note": "synthetic benchmark; no real data"}
    for family in ("primary", "secondary"):
        if family in spec:
            metrics[family] = run_tests(settings, spec[family])
    if "selection" in spec:
        metrics["selection"] = select_condition(summary, spec["selection"])
    script = Path(__file__).read_bytes()
    out = recorder.write(text, json_ready(metrics), {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_table(out / "summary.csv", summary)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/combination_cleaning.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
