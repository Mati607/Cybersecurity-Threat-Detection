"""End-to-end test of the training-window cleaning experiment on a tiny configuration."""

from __future__ import annotations

import csv
import json

import pytest

pytest.importorskip("tomllib")
np = pytest.importorskip("numpy")

from experiments.datamodeling_score import REFERENCE  # noqa: E402
from experiments.training_window_cleaning import (  # noqa: E402
    DETECTION_FIELDS,
    HELD_OUT,
    INCIDENT,
    NONE,
    PLANTED_ALL,
    PLANTED_CONTAMINATION,
    RANDOM,
    SELF_ANOMALY,
    average,
    held_out_window,
    run,
)
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402

CONFIG = """seeds = [0, 1]
output_root = "{root}"
slug = "t"
[base]
train_sessions = 12
test_sessions = 6
test_attacks = 2
camouflage = "full"
contamination_rate = 0.1
poison_rate = 0.1
[attribution]
unit_kind = "process_tree"
checkpoint_every = 2
reference_seed_offsets = [0, 7]
trak_seed_offsets = [19]
evaluation_seed_offsets = [23, 29]
trak = {{ projection_dim = 8, models = 2, damping = 1.0 }}
gauss_newton_damping = 1e-2
budgets = {budgets}
primary_budget = 2
random = {{ draws = 2, seed_offset = 31 }}
folds = 2
quantile = 0.9
held_out = {{ seed_offset = 50, overrides = {{ test_sessions = 8, test_attacks = 4 }} }}
[detector]
name = "convex"
kind = "flash"
embedding = {{ vector_size = 6, epochs = 1 }}
classifier = {{ hidden = 4, epochs = 4, normalize_output = false, double_softmax = false }}
"""

RANKED = {REFERENCE, "whole_gauss_newton@0.01", "trak_k8_m2_d1", "tracin_adam", SELF_ANOMALY, RANDOM}


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    root = tmp_path_factory.mktemp("results")
    path = root / "config.toml"
    path.write_text(CONFIG.format(root=root, budgets="[1, 2]"), encoding="utf-8")
    out = run(path)
    return out, json.loads((out / "metrics.json").read_text(encoding="utf-8"))


def test_writes_every_record(result):
    out, metrics = result
    assert {p.name for p in out.iterdir()} == {
        "config.toml", "metrics.json", "env.json", "detection.csv", "comparisons.csv",
    }  # fmt: skip
    assert "synthetic" in metrics["note"]
    assert [r["seed"] for r in metrics["per_seed"]] == [0, 1]


def test_every_method_removes_its_budget(result):
    for row in result[1]["per_seed"]:
        assert set(row["grid"]["ranked"]) == RANKED
        for method, cells in row["grid"]["ranked"].items():
            for budget, cell in cells.items():
                assert [len(r) for r in cell["removed"]] == [int(budget)] * (2 if method == RANDOM else 1)
                composition = cell["composition"]
                assert composition["contaminated"] + composition["poisoned"] + composition["clean"] == int(budget)
        fixed = row["grid"]["fixed"]
        assert fixed[NONE]["removed"] == [[]]
        assert fixed[PLANTED_CONTAMINATION]["composition"]["clean"] == 0
        assert fixed[PLANTED_CONTAMINATION]["composition"]["poisoned"] == 0
        assert set(fixed[PLANTED_CONTAMINATION]["removed"][0]) <= set(fixed[PLANTED_ALL]["removed"][0])


def test_held_out_window_is_disjoint_from_the_benchmark():
    config = BenchmarkConfig(seed=0, train_sessions=12, test_sessions=6, test_attacks=2)
    bench = generate_benchmark(config)
    held = held_out_window(config, {"seed_offset": 50, "overrides": {"test_sessions": 8, "test_attacks": 4}})
    assert len({c.template for c in held.truth.chains}) == 4
    assert not set(held.test.nodes) & (set(bench.test.nodes) | set(bench.train.nodes))


def test_comparisons_are_paired_differences_of_the_primary_budget(result):
    metrics = result[1]
    rows = metrics["per_seed"]
    got = metrics["summary"]["comparisons"][NONE][REFERENCE]["process_roc_auc"]
    differences = [
        r["grid"]["ranked"][REFERENCE]["2"][HELD_OUT]["process_roc_auc"]
        - r["grid"]["fixed"][NONE][HELD_OUT]["process_roc_auc"]
        for r in rows
    ]
    assert got["mean_difference"] == pytest.approx(np.mean(differences))
    assert got["pairs"] == 2
    assert set(metrics["summary"]["comparisons"]) == {NONE, RANDOM, SELF_ANOMALY}


def test_transfer_reports_every_incident_template(result):
    for row in result[1]["per_seed"]:
        assert set(row["transfer"]) == RANKED - {SELF_ANOMALY, RANDOM}
        for method in row["transfer"].values():
            # two incident attacks cover the first two templates; the held-out window has all four
            assert len(method["unseen"]) == 2
            assert set(method["unseen"]) == set(method["none"]) == set(method["all"])


def test_tables_match_the_metrics(result):
    out, metrics = result
    with (out / "detection.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 * (3 + 2 * len(RANKED))
    for row in rows:
        summary = metrics["summary"]
        planted = row["budget"] == "planted"
        cell = summary["fixed"][row["method"]] if planted else summary["ranked"][row["method"]][row["budget"]]
        assert row["window"] in (INCIDENT, HELD_OUT)
        for field in DETECTION_FIELDS:
            assert float(row[f"{field}_mean"]) == pytest.approx(cell[row["window"]][field]["mean"], abs=1e-6)


def test_primary_budget_must_be_evaluated(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(CONFIG.format(root=tmp_path, budgets="[1]"), encoding="utf-8")
    with pytest.raises(ValueError):
        run(path)


def test_average_is_field_wise():
    assert average([{"a": 1.0, "b": 0.0}, {"a": 3.0, "b": 1.0}]) == {"a": 2.0, "b": 0.5}
