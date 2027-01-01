"""Does naming the evidence help to name the training data behind it?

Every malicious process of a test window is explained twice under the
calibrated combination of token rarity and the FLASH-style classifier: which
of its events carry the score, and which training process trees hold it
down. :mod:`xpids.report` joins the two by attributing the *evidence events*
to training trees and not the whole process. This experiment measures both
halves against the planted ground truth, with a contaminated training window.

Event rankings (``events:<name>``), over the process's own events:

* ``combination``: fall in the combined surprisal without the event;
* ``rarity_part`` and ``classifier_part``: one component's fall;
* ``token_rarity``: the event's highest token surprisal, which needs no
  explanation of the detector;
* ``random``: uniform scores.

They are judged by the average precision of attack steps and by necessity,
the fall in the combined surprisal without the top events.

Tree rankings (``trees:<name>``):

* ``whole``: attribution of the combined score, exact for token rarity and by
  Gauss-Newton influence for the classifier, as in
  ``experiments.combination_cleaning``;
* ``whole_rarity``: attribution of the whole token-rarity score;
* ``evidence_<k>``: attribution of the top ``k`` evidence events only;
* ``similarity``: overlap of a tree's tokens with the process's tokens, which
  needs no detector at all.

They are judged by the average precision of the contaminated trees that hold
an attack of the *same template* as the explained process, and by whether one
is among the first ``listed`` trees. Processes whose template the training
window lacks have nothing to find and are left out of these averages.

The condition ``report`` holds facts about the explained processes: whether a
report with ``report_size`` events lists any contaminated tree, and the
largest effect of a tree on the evidence. Its parts ``benign`` and
``false_alarms`` hold the same for all benign processes and for the flagged
ones. A setting with a ``test`` table takes its test window from another
benchmark with those overrides, for example with attacks of other templates
than the ones that contaminate the training window.

Values are averaged over processes, then over classifier seeds; summaries
and tests are over benchmark seeds. All results are on the synthetic
benchmark.

Run: ``python -m experiments.joint_reports --config configs/joint_reports.toml``
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import time
import tomllib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from experiments.combination_cleaning import COMBINATION, FLASH, RARITY, classifier_attribution
from experiments.contamination_tolerance import FittedWindow, fit_windows, select_condition
from experiments.event_explanations import Row, json_ready, mean_rows
from experiments.root_processes import summarise_parts
from experiments.routed_detector import run_tests, write_table
from xpids.attribution import (
    AttributionMatrix,
    TokenLedger,
    UnitKind,
    labels_from,
    leave_group_out,
    training_units,
    units_containing,
)
from xpids.attribution.calibrated import calibrated_attribution
from xpids.detectors import TokenRarityDetector
from xpids.evaluation import average_precision
from xpids.explain import CombinationExplainer, EventEvidence, StepRecovery, top_events
from xpids.graph import NodeType
from xpids.report import JointReport, ReportBuilder, evidence_attribution
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.truth import Split

Rows = Dict[str, Row]
UnitScores = Mapping[str, float]


@dataclass(frozen=True)
class ReportSettings:
    """The ``[reports]`` table: sizes of the two halves of a report."""

    evidence_sizes: Tuple[int, ...]
    report_size: int
    listed: int
    necessity_size: int

    @classmethod
    def parse(cls, table: Mapping) -> "ReportSettings":
        """Read the table."""
        return cls(
            tuple(table["evidence_sizes"]), table["report_size"], table["listed"], table["necessity_size"]
        )


@dataclass
class ReportStudy:
    """Everything that reports on one benchmark share, whichever classifier seed they use."""

    bench: Benchmark
    settings: ReportSettings
    units: List = field(init=False)
    ledger: TokenLedger = field(init=False)
    templates: Dict[str, str] = field(init=False)
    similar: Dict[str, Dict[str, float]] = field(init=False)

    def __post_init__(self) -> None:
        train = self.bench.train
        self.units = training_units(train, UnitKind.PROCESS_TREE)
        self.ledger = TokenLedger(train, self.bench.observed_train_labels(), self.units)
        chains = self.bench.truth.chains_in(Split.TEST)
        self.templates = {p: c.template for c in chains for p in c.processes}
        self.targets = [u for u in self.bench.test.node_order() if u in self.templates]
        self.steps = self.bench.truth.attack_step_edges(Split.TEST)
        self.contaminated = units_containing(self.units, self.bench.truth.contaminated_train_processes())
        self.similar = token_overlap(self.bench, self.units, self.targets)
        self.rarity = self.ledger.attribution(self.bench.test, self.targets)

    def same_attack(self, template: str) -> Set[str]:
        """Training trees that hold a planted attack of ``template``."""
        chains = [c for c in self.bench.truth.chains_in(Split.TRAIN) if c.template == template]
        return {u.unit_id for u in self.units for c in chains if u.overlaps(set(c.processes))}

    def evidence_trees(self, evidence: EventEvidence, size: int) -> UnitScores:
        """Attribution of the top ``size`` evidence events to the training trees."""
        chosen = [self.bench.test.events[evidence.events[c]] for c in evidence.top(size, own_only=True)]
        return evidence_attribution(self.ledger, chosen)

    def report_row(self, evidence: EventEvidence, threshold: float) -> Row:
        """Facts about one report, which need no template and so exist for benign processes too."""
        trees = self.evidence_trees(evidence, self.settings.report_size)
        first = sorted(trees, key=lambda u: -trees[u])[: self.settings.listed]
        return {
            "flagged": float(evidence.surprisal > threshold),
            "surprisal": evidence.surprisal,
            "own_events": float(sum(evidence.own)),
            "lists_contaminated": float(any(u in self.contaminated and trees[u] > 0 for u in first)),
            "largest_effect": max(trees.values()),
        }

    def event_rankings(self, evidence: EventEvidence, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        """Scores over the columns of ``evidence`` for every event ranking."""
        process, events = NodeType.PROCESS.class_index, self.bench.test.events
        surprisal = self.ledger.detector.surprisal
        return {
            "combination": evidence.effects,
            "rarity_part": evidence.by_component[RARITY],
            "classifier_part": evidence.by_component[FLASH],
            "token_rarity": np.array([max(surprisal(t, process) for t in events[i].tokens()) for i in evidence.events]),
            "random": rng.random(len(evidence.events)),
        }

    def tree_rankings(self, evidence: EventEvidence, whole: AttributionMatrix) -> Dict[str, UnitScores]:
        """Scores over the training trees for every tree ranking."""
        column = whole.targets.index(evidence.target)
        rankings: Dict[str, UnitScores] = {
            "whole": dict(zip(whole.units, whole.deltas[:, column].tolist())),
            "whole_rarity": dict(zip(self.rarity.units, self.rarity.deltas[:, column].tolist())),
            "similarity": self.similar[evidence.target],
        }
        for size in self.settings.evidence_sizes:
            rankings[f"evidence_{size}"] = self.evidence_trees(evidence, size)
        return rankings


def setting_benchmark(seed: int, overrides: Mapping, spec: Dict) -> Benchmark:
    """The benchmark of one seed and setting; a ``test`` table takes the test window from another benchmark."""
    table = dict(overrides)
    other = table.pop("test", None)
    config = BenchmarkConfig(seed=seed, **{**spec["base"], **table})
    bench = generate_benchmark(config)
    if other is None:
        return bench
    tested = generate_benchmark(config.with_overrides(seed=seed + spec["test_seed_offset"], **other))
    chains = [*bench.truth.chains_in(Split.TRAIN), *tested.truth.chains_in(Split.TEST)]
    return dataclasses.replace(bench, test=tested.test, truth=dataclasses.replace(bench.truth, chains=chains))


def token_overlap(bench: Benchmark, units: Sequence, targets: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Jaccard overlap between each target's tokens and those of each unit's events."""
    documents = bench.test.node_tokens()
    owner = {p: u.unit_id for u in units for p in u.processes}
    held: Dict[str, Set[str]] = defaultdict(set)
    for event in bench.train.events:
        held[owner[event.actor_id]].update(event.tokens())
    return {
        t: {
            u.unit_id: len(held[u.unit_id] & set(documents[t])) / len(held[u.unit_id] | set(documents[t]))
            for u in units
        }
        for t in targets
    }


def judge_events(
    scores: np.ndarray,
    evidence: EventEvidence,
    steps: Set[int],
    explainer: CombinationExplainer,
    size: int,
    rng: np.random.Generator,
) -> Row:
    """Recovery of attack steps among the process's own events, and necessity of the top ``size``."""
    own = [c for c in range(len(evidence.events)) if evidence.own[c]]
    recovery = StepRecovery.of(scores[own], [evidence.events[c] in steps for c in own])
    top = frozenset(own[i] for i in top_events(scores[own], size, rng))
    return {
        "average_precision": recovery.average_precision,
        "prevalence": recovery.prevalence,
        "necessity": float(explainer.necessity(evidence.target, [top])[0]),
    }


def judge_trees(scores: UnitScores, attacks: Set[str], listed: int) -> Row:
    """How well a tree ranking puts ``attacks`` first; undefined without any."""
    if not attacks:
        return {"average_precision": math.nan, "listed": math.nan}
    units = list(scores)
    first = sorted(units, key=lambda u: -scores[u])[:listed]
    return {
        "average_precision": average_precision([scores[u] for u in units], [int(u in attacks) for u in units]),
        "listed": float(any(u in attacks and scores[u] > 0 for u in first)),
    }


def explain_window(study: ReportStudy, window: FittedWindow, spec: Dict, offset: int) -> Dict[str, Dict[str, Row]]:
    """One row per condition and malicious process for one classifier seed; ``report`` holds facts about the process."""
    bench, settings = study.bench, study.settings
    detector = COMBINATION.calibrated(window)
    explainer = CombinationExplainer(detector, bench.test, RARITY, FLASH)
    influence = classifier_attribution(window, study.targets, study.units, spec["gauss_newton_damping"])
    whole = calibrated_attribution(detector, bench.test, {RARITY: study.rarity, FLASH: influence})
    rng = np.random.default_rng([bench.config.seed, offset])
    rows: Dict[str, Dict[str, Row]] = defaultdict(dict)
    for target in study.targets:
        evidence = explainer.evidence(target)
        attacks = study.same_attack(study.templates[target])
        for name, scores in study.event_rankings(evidence, rng).items():
            rows[f"events:{name}"][target] = judge_events(
                scores, evidence, study.steps, explainer, settings.necessity_size, rng
            )
        for name, scores in study.tree_rankings(evidence, whole).items():
            rows[f"trees:{name}"][target] = judge_trees(scores, attacks, settings.listed)
        rows["report"][target] = study.report_row(evidence, -math.log(1.0 - spec["quantile"]))
    return rows


def benign_rows(study: ReportStudy, window: FittedWindow, threshold: float) -> Rows:
    """Mean report facts over the benign processes of one classifier seed, and over the flagged ones."""
    test = study.bench.test
    explainer = CombinationExplainer(COMBINATION.calibrated(window), test, RARITY, FLASH)
    benign = [u for u in test.node_order() if test.nodes[u].is_process() and u not in study.templates]
    rows = [study.report_row(explainer.evidence(u), threshold) for u in benign]
    alarms = [r for r in rows if r["flagged"]]
    return {
        "benign": {**mean_rows(rows), "count": float(len(rows))},
        "false_alarms": {**(mean_rows(alarms) or dict.fromkeys(rows[0], math.nan)), "count": float(len(alarms))},
    }


def grouped(rows: Dict[str, Dict[str, Row]]) -> Dict[str, Rows]:
    """Mean rows over all malicious processes and over the flagged ones."""
    flagged = [t for t, r in rows["report"].items() if r["flagged"]]
    return {
        condition: {
            "all": mean_rows(list(by_target.values())),
            "flagged": mean_rows([by_target[t] for t in flagged])
            or {k: math.nan for k in next(iter(by_target.values()))},
        }
        for condition, by_target in rows.items()
    }


def ledger_check(study: ReportStudy) -> Dict[str, float]:
    """Time of the ledger and of refits for the same attribution, and their largest disagreement."""
    bench = study.bench
    observed = bench.observed_train_labels()
    started = time.perf_counter()
    counted = TokenLedger(bench.train, observed, study.units).attribution(bench.test, study.targets)
    between = time.perf_counter()
    labels = labels_from(dict(zip(bench.train.node_order(), observed)))
    refitted = leave_group_out(TokenRarityDetector, bench.train, labels, bench.test, study.targets, study.units)
    ended = time.perf_counter()
    return {
        "ledger_seconds": between - started,
        "refit_seconds": ended - between,
        "largest_difference": float(np.abs(counted.deltas - refitted.deltas).max()),
    }


def example_report(study: ReportStudy, window: FittedWindow, threshold: float) -> Optional[JointReport]:
    """The report on the flagged process with the highest surprisal among those whose attack contaminates training."""
    explainer = CombinationExplainer(COMBINATION.calibrated(window), study.bench.test, RARITY, FLASH)
    candidates = [explainer.evidence(t) for t in study.targets if study.same_attack(study.templates[t])]
    flagged = [e for e in candidates if e.surprisal > threshold]
    if not flagged:
        return None
    builder = ReportBuilder(study.bench.train, study.bench.test, study.ledger, threshold)
    return builder.build(max(flagged, key=lambda e: e.surprisal), study.settings.report_size, study.settings.listed)


def run_seed(seed: int, overrides: Dict, spec: Dict, settings: ReportSettings) -> Tuple[Dict, Optional[JointReport]]:
    """All rankings on one benchmark, averaged over classifier seeds, and one example report."""
    bench = setting_benchmark(seed, overrides, spec)
    study = ReportStudy(bench, settings)
    windows = fit_windows(bench, seed, spec)
    runs = [grouped(explain_window(study, w, spec, o)) for w, o in zip(windows, spec["classifier_seeds"])]
    conditions = {c: {part: mean_rows([r[c][part] for r in runs]) for part in runs[0][c]} for c in runs[0]}
    threshold = -math.log(1.0 - spec["quantile"])
    benign = [benign_rows(study, w, threshold) for w in windows]
    conditions["report"].update({part: mean_rows([r[part] for r in benign]) for part in benign[0]})
    conditions["ledger"] = {"cost": ledger_check(study)}
    contaminated = {t: len(study.same_attack(t)) for t in sorted(set(study.templates.values()))}
    result = {
        "seed": seed,
        "units": len(study.units),
        "targets": len(study.targets),
        "contaminated_trees_by_template": contaminated,
        "conditions": conditions,
    }
    return result, example_report(study, windows[0], threshold)


def run(config_path: Path) -> Path:
    """Run every setting and seed in ``config_path`` and record the results and one example report."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    reports = ReportSettings.parse(spec["reports"])
    results = {
        name: [run_seed(seed, overrides, spec, reports) for seed in spec["seeds"]]
        for name, overrides in spec["settings"].items()
    }
    settings = {name: [r for r, _ in pairs] for name, pairs in results.items()}
    summary = {
        name: {c: summarise_parts([s["conditions"][c] for s in per_seed]) for c in per_seed[0]["conditions"]}
        for name, per_seed in settings.items()
    }
    metrics = {"per_seed": settings, "summary": summary, "note": "synthetic benchmark; no real data"}
    for family in ("primary", "secondary"):
        if family in spec:
            metrics[family] = run_tests(settings, spec[family])
    if "selection" in spec:
        metrics["selection"] = select_condition(summary, spec["selection"])
    script = Path(__file__).read_bytes()
    out = recorder.write(text, json_ready(metrics), {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_table(out / "summary.csv", summary)
    examples = [report for pairs in results.values() for _, report in pairs if report is not None]
    if examples:
        header = "<!-- Synthetic benchmark; written by experiments/joint_reports.py. -->\n"
        (out / "example_report.md").write_text(header + examples[0].to_markdown(), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/joint_reports.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
