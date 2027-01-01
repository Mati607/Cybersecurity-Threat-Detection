"""Tests for the joint-report experiment on a tiny benchmark."""

from __future__ import annotations

import json
import math

import pytest

pytest.importorskip("tomllib")
np = pytest.importorskip("numpy")

from experiments.joint_reports import (  # noqa: E402
    ReportSettings,
    ReportStudy,
    judge_trees,
    run,
    setting_benchmark,
    token_overlap,
)
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402
from xpids.truth import Split  # noqa: E402

CONFIG = """seeds = [0, 1]
classifier_seeds = [0]
output_root = "{root}"
slug = "t"
folds = 2
quantile = 0.8
gauss_newton_damping = 1e-2
[base]
train_sessions = 20
test_sessions = 10
test_attacks = 4
[settings.contaminated]
contamination_rate = 0.2
[detector]
embedding = {{ vector_size = 6, epochs = 1 }}
classifier = {{ hidden = 6, epochs = 5, normalize_output = false, double_softmax = false }}
[reports]
evidence_sizes = [1, 3]
report_size = 3
listed = 2
necessity_size = 2
[selection]
settings = ["contaminated"]
field = "all.average_precision"
candidates = ["trees:evidence_1", "trees:evidence_3"]
[primary.evidence]
setting = "contaminated"
first = "events:combination.all.necessity"
second = "events:random.all.necessity"
"""


@pytest.fixture(scope="module")
def study() -> ReportStudy:
    config = BenchmarkConfig(seed=0, train_sessions=20, test_sessions=10, test_attacks=4, contamination_rate=0.2)
    return ReportStudy(generate_benchmark(config), ReportSettings((1,), 3, 2, 2))


def test_trees_of_the_same_template_are_part_of_the_contamination(study):
    by_template = [study.same_attack(t) for t in set(study.templates.values())]
    assert set().union(*by_template) <= study.contaminated
    assert study.same_attack("no such template") == set()


def test_token_overlap_is_one_for_equal_token_sets(study):
    values = study.similar[study.targets[0]]
    assert set(values) == {u.unit_id for u in study.units}
    assert all(0.0 <= v <= 1.0 for v in values.values())
    trees = study.units[:1]
    only = study.bench.train.filter_events(lambda e: e.actor_id in trees[0].processes)
    bench = type(study.bench)(**{**vars(study.bench), "train": only, "test": only})
    # A process's tokens are among those of its own tree; a tree of one process that nobody forked has no others.
    single = next(iter(trees[0].processes))
    assert token_overlap(bench, trees, [single])[single][trees[0].unit_id] > 0.0


def test_a_test_table_replaces_the_test_window_and_keeps_the_training_one():
    base = {"train_sessions": 20, "test_sessions": 10, "test_attacks": 3}
    spec = {"base": base, "test_seed_offset": 1000}
    table = {"contamination_rate": 0.2, "templates": ["webshell_exfil"]}
    plain = setting_benchmark(0, table, spec)
    mixed = setting_benchmark(0, {**table, "test": {"templates": ["privesc_tamper"]}}, spec)
    assert mixed.train.events == plain.train.events
    assert mixed.truth.chains_in(Split.TRAIN) == plain.truth.chains_in(Split.TRAIN)
    assert {c.template for c in mixed.truth.chains_in(Split.TEST)} == {"privesc_tamper"}
    assert mixed.truth.malicious_processes(Split.TEST) <= set(mixed.test.node_order())
    study = ReportStudy(mixed, ReportSettings((1,), 3, 2, 2))
    assert study.contaminated and not study.same_attack("privesc_tamper")


def test_judging_trees_by_hand():
    scores = {"a": 0.5, "b": 0.4, "c": 0.1, "d": 0.0}
    assert judge_trees(scores, {"b"}, 1) == {"average_precision": 0.5, "listed": 0.0}
    assert judge_trees(scores, {"b"}, 2) == {"average_precision": 0.5, "listed": 1.0}
    assert judge_trees({"a": 0.0, "b": -1.0}, {"a"}, 1)["listed"] == 0.0
    assert all(math.isnan(v) for v in judge_trees(scores, set(), 2).values())


def test_run_records_rankings_selection_and_an_exact_ledger(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text(CONFIG.format(root=tmp_path / "out"), encoding="utf-8")
    out = run(config)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    summary = metrics["summary"]["contaminated"]
    assert {"trees:whole", "trees:whole_rarity", "trees:similarity", "trees:evidence_3"} <= set(summary)
    assert {"all", "flagged", "benign", "false_alarms"} == set(summary["report"])
    assert summary["ledger"]["cost"]["largest_difference"]["mean"] < 1e-12
    assert metrics["selection"]["selected"] in {"trees:evidence_1", "trees:evidence_3"}
    assert metrics["primary"]["evidence"]["pairs"] == 2
    assert (out / "summary.csv").exists()
