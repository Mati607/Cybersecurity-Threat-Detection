"""Tests for training-window cleaning, on hand-made windows and a rule-based detector."""

from __future__ import annotations

from typing import List, Sequence

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.units import UnitKind, training_units  # noqa: E402
from xpids.cleaning import (  # noqa: E402
    CleaningEvaluator,
    CleaningPlan,
    cleaned_benchmark,
    plan_from_scores,
    random_plans,
    removal_composition,
)
from xpids.detectors.base import NodeDetector  # noqa: E402
from xpids.graph import (  # noqa: E402
    EventType,
    NodeType,
    ObjectProperties,
    ProvenanceEvent,
    ProvenanceGraph,
    ProvenanceNode,
)
from xpids.synth import Benchmark, BenchmarkConfig  # noqa: E402
from xpids.truth import AttackChain, GroundTruth, PoisonedSample, Split  # noqa: E402


def window(reads):
    """Graph in which each process reads the listed paths; file nodes are shared by path."""
    g = ProvenanceGraph()
    clock = 0
    for process, paths in reads.items():
        for path in paths:
            g.add_node(ProvenanceNode(process, NodeType.PROCESS, "sh"))
            g.add_node(ProvenanceNode(f"file:{path}", NodeType.FILE, path))
            g.add_event(
                ProvenanceEvent(process, f"file:{path}", EventType.READ, clock, "sh", ObjectProperties(path=path))
            )
            clock += 1
    return g


def chain(name, template, split, processes):
    members = frozenset(processes)
    return AttackChain(name, template, split, (), members, members, processes[0])


class UnseenPathDetector(NodeDetector):
    """Scores a process by the number of distinct paths it reads that training never read, plus ``bias``."""

    fits = 0

    def __init__(self, bias: float = 0.0) -> None:
        self.bias = bias
        self.known: set = set()

    def fit(self, graph: ProvenanceGraph, labels: Sequence[int]) -> "UnseenPathDetector":
        assert len(labels) == len(graph.node_order())
        type(self).fits += 1
        self.known = {e.object_id for e in graph.events}
        return self

    def score(self, graph: ProvenanceGraph) -> List[float]:
        reads = {u: {e.object_id for e in graph.events if e.actor_id == u} for u in graph.node_order()}
        return [len(reads[u] - self.known) + self.bias for u in graph.node_order()]


# t2 is attack activity in training that reads the attack's file "x"; t3 is a poisoned process that reads "y".
TRAIN = {"t0": ["a", "b"], "t1": ["a"], "t2": ["x", "a"], "t3": ["y"], "t4": ["b", "a", "b", "a"]}


@pytest.fixture
def bench():
    truth = GroundTruth(
        chains=[
            chain("c-train", "alpha", Split.TRAIN, ["t2"]),
            chain("c1", "alpha", Split.TEST, ["m1"]),
            chain("c2", "beta", Split.TEST, ["m2"]),
        ],
        poisoned=[PoisonedSample("t3", frozenset(["t3"]), "beta")],
        flipped_train_labels={"t2": 2},
    )
    test = window({"b1": ["a"], "b2": ["b", "z"], "m1": ["x"], "m2": ["y", "x"]})
    return Benchmark(BenchmarkConfig(), window(TRAIN), test, truth)


@pytest.fixture
def units(bench):
    return training_units(bench.train, UnitKind.PROCESS)


def evaluator(bench, units, seeds=(0,), **kwargs):
    UnseenPathDetector.fits = 0
    return CleaningEvaluator(lambda seed: lambda: UnseenPathDetector(seed), seeds, bench, units, {"w": bench}, **kwargs)


def test_plan_takes_the_highest_scores_with_ties_by_unit_order(units):
    scores = {"t0": 0.1, "t1": 0.5, "t2": 0.9, "t3": 0.5, "t4": -1.0}
    assert plan_from_scores("m", scores, units, 2).removed == ("t2", "t1")
    assert plan_from_scores("m", scores, units, 3).removed == ("t2", "t1", "t3")
    assert plan_from_scores("m", scores, units, 0) == CleaningPlan("m", ())


@pytest.mark.parametrize("budget", [-1, 5])
def test_plans_cannot_remove_the_whole_window(units, budget):
    with pytest.raises(ValueError):
        plan_from_scores("m", {u.unit_id: 0.0 for u in units}, units, budget)
    with pytest.raises(ValueError):
        random_plans("r", units, budget, 1, 0)


def test_random_plans_are_seeded_distinct_draws_without_replacement(units):
    plans = random_plans("r", units, 3, 20, seed=4)
    assert plans == random_plans("r", units, 3, 20, seed=4)
    assert plans != random_plans("r", units, 3, 20, seed=5)
    assert all(len(set(p.removed)) == p.budget == 3 for p in plans)
    assert {u for p in plans for u in p.removed} == {"t0", "t1", "t2", "t3", "t4"}


def test_composition_counts_each_kind_of_unit_and_the_dropped_events(bench, units):
    got = removal_composition(bench, units, CleaningPlan("m", ("t2", "t3", "t4")))
    assert (got.contaminated, got.poisoned, got.clean) == (1, 1, 1)
    assert got.event_fraction == pytest.approx(7 / 10)  # 2 + 1 + 4 of 10 events
    assert removal_composition(bench, units, CleaningPlan("none", ())).to_dict() == {
        "contaminated": 0.0,
        "poisoned": 0.0,
        "clean": 0.0,
        "event_fraction": 0.0,
    }


def test_cleaned_benchmark_drops_only_the_training_units(bench, units):
    cleaned = cleaned_benchmark(bench, [u for u in units if u.unit_id == "t3"])
    assert "t3" not in cleaned.train.nodes and "file:y" not in cleaned.train.nodes
    assert len(cleaned.train.events) == 9
    assert cleaned.test is bench.test
    # the flipped label of t2 is still applied, at its new position
    assert cleaned.observed_train_labels()[cleaned.train.node_order().index("t2")] == 2
    assert "t3" in bench.train.nodes
    assert cleaned_benchmark(bench, []) is bench


def test_removing_the_contamination_reveals_the_attack_it_masked(bench, units):
    ev = evaluator(bench, units)
    before = ev.scores(CleaningPlan("none", ()))["w"][0]
    after = ev.scores(CleaningPlan("planted", ("t2",)))["w"][0]
    assert [before[u] for u in ("b1", "b2", "m1", "m2")] == [0, 1, 0, 0]
    assert [after[u] for u in ("b1", "b2", "m1", "m2")] == [0, 1, 1, 1]
    # before: m1 and m2 tie with b1 (one half each) and lose to b2 -> 1 / 4
    assert ev.ranking(CleaningPlan("none", ()), "w")["process_roc_auc"] == pytest.approx(0.25)
    # after: both beat b1 and tie with b2 -> (2 * 1.5) / 4
    assert ev.ranking(CleaningPlan("planted", ("t2",)), "w")["process_roc_auc"] == pytest.approx(0.75)


def test_template_quality_after_removing_all_corruption(bench, units):
    ev = evaluator(bench, units)
    # removing t2 and t3 leaves x and y unseen: m1 scores 1 (beats b1, ties b2), m2 scores 2 (beats both)
    assert ev.by_template(CleaningPlan("all", ("t2", "t3")), "w") == {"alpha": 0.75, "beta": 1.0}


def test_reports_use_the_threshold_recalibrated_on_the_cleaned_window(bench, units):
    ev = evaluator(bench, units, folds=4, quantile=0.5)
    plan = CleaningPlan("planted", ("t2", "t3"))
    # t0, t1 and t4 share their files, so every held-out score is 0 and so is the threshold
    assert ev.thresholds(plan) == [0.0]
    report = ev.evaluate(plan).reports["w"][0]
    assert (report.detector, report.threshold) == ("planted", 0.0)
    assert (report.process_recall, report.false_alarms, report.chains_detected) == (1.0, 1, 2)
    # with the corruption kept, t2 and t3 hold files nobody else reads, but both attacks go unnoticed
    assert ev.evaluate(CleaningPlan("none", ())).reports["w"][0].process_recall == 0.0


def test_template_detection_averages_the_chains_of_each_template(bench, units):
    ev = evaluator(bench, units, folds=4, quantile=0.5)
    # removing t2 alone leaves y known from t3: m1 and m2 each score 1 for the unseen x
    got = ev.evaluate(CleaningPlan("planted", ("t2",)))
    assert ev.thresholds(CleaningPlan("planted", ("t2",))) == [0.0]
    assert got.template_detection("w") == {"alpha": 1.0, "beta": 1.0}
    assert ev.evaluate(CleaningPlan("none", ())).template_detection("w") == {"alpha": 0.0, "beta": 0.0}


def test_means_average_over_classifier_seeds(bench, units):
    ev = evaluator(bench, units, seeds=(0, 2), folds=2, quantile=1.0)
    got = ev.evaluate(CleaningPlan("none", ()))
    rows = [r.to_dict() for r in got.reports["w"]]
    assert got.seeds == (0, 2) and len(rows) == 2
    assert rows[1]["threshold"] == rows[0]["threshold"] + 2  # the bias shifts scores and threshold alike
    assert got.mean("w", ("threshold",)) == {"threshold": rows[0]["threshold"] + 1}


def test_equal_removals_share_their_fits_whatever_their_order_and_name(bench, units):
    ev = evaluator(bench, units, seeds=(0, 1), folds=3)
    first = ev.evaluate(CleaningPlan("a", ("t1", "t2")))
    assert ev.fits == UnseenPathDetector.fits == 2 * (3 + 1)
    second = ev.evaluate(CleaningPlan("b", ("t2", "t1")))
    ev.ranking(CleaningPlan("c", ("t1", "t2")), "w")
    assert ev.fits == UnseenPathDetector.fits == 8
    assert second.mean("w", ("process_roc_auc",)) == first.mean("w", ("process_roc_auc",))
    ev.ranking(CleaningPlan("d", ("t1",)), "w")  # threshold-free: one fit per seed
    assert ev.fits == UnseenPathDetector.fits == 10


def test_evaluator_rejects_units_outside_the_window(bench, units):
    with pytest.raises(KeyError):
        evaluator(bench, units).scores(CleaningPlan("m", ("nobody",)))
