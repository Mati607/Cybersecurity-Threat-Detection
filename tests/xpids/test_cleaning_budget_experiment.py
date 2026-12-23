"""End-to-end test of the cleaning-budget experiment on a tiny configuration."""

from __future__ import annotations

import csv
import json

import pytest

pytest.importorskip("tomllib")
np = pytest.importorskip("numpy")

from experiments.cleaning_budget import (  # noqa: E402
    ABSENT,
    DETECTION_FIELDS,
    FIELDS,
    FIXED,
    GAUSS_NEWTON,
    NONE,
    PLANTED_CONTAMINATION,
    RANDOM,
    RANKINGS,
    SELF_ANOMALY,
    STOPPED,
    primary_tests,
    run,
    variant,
)

CONFIG = """output_root = "{root}"
slug = "t"
[base]
train_sessions = 12
test_sessions = 6
test_attacks = 4
camouflage = "full"
poison_rate = 0.1
[cleaning]
unit_kind = "process_tree"
checkpoint_every = 4
trak_seed_offsets = [19]
evaluation_seed_offsets = [23]
trak = {{ projection_dim = 8, models = 2, damping = 1.0 }}
gauss_newton_damping = 1e-2
fixed_budget = 2
random = {{ draws = 2, seed_offset = 31 }}
folds = 2
quantile = 0.9
held_out = {{ seed_offset = 50, overrides = {{ test_sessions = 8, test_attacks = 4 }} }}
primary = {{ rate = 0.1, methods = ["gauss_newton/fixed", "self_anomaly/fixed"], metrics = ["process_average_precision", "chain_detection_rate"] }}
stopping = {{ cuts = [2.0, 4.0], max_budget = 3 }}
development = {{ seeds = [{development}], rates = [0.0, 0.1] }}
[cleaning.confirmation]
"0.1" = [1, 2]
"0.0" = [1]
[detector]
name = "convex"
kind = "flash"
embedding = {{ vector_size = 6, epochs = 1 }}
classifier = {{ hidden = 4, epochs = 4, normalize_output = false, double_softmax = false }}
"""

ALWAYS = {NONE, PLANTED_CONTAMINATION, RANDOM, *(variant(r, b) for r in RANKINGS for b in (FIXED, STOPPED))}


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    root = tmp_path_factory.mktemp("results")
    path = root / "config.toml"
    path.write_text(CONFIG.format(root=root, development=0), encoding="utf-8")
    out = run(path)
    return out, json.loads((out / "metrics.json").read_text(encoding="utf-8"))


def test_writes_every_record(result):
    out, metrics = result
    assert {p.name for p in out.iterdir()} == {
        "config.toml", "metrics.json", "env.json", "detection.csv", "comparisons.csv",
    }  # fmt: skip
    assert "synthetic" in metrics["note"]
    assert {rate: [r["seed"] for r in rows] for rate, rows in metrics["per_window"].items()} == {"0.1": [1, 2], "0": [1]}


def test_methods_and_budgets(result):
    for rate, rows in result[1]["per_window"].items():
        for row in rows:
            contaminated = rate != "0"
            assert set(row["methods"]) == (ALWAYS | {variant(GAUSS_NEWTON, ABSENT)} if contaminated else ALWAYS)
            assert (row["contaminated_units"] > 0) == contaminated
            for name, cell in row["methods"].items():
                sizes = [len(u) for u in cell["units"]]
                if name == RANDOM:
                    assert sizes == [2, 2]
                elif name.endswith(STOPPED):
                    assert sizes[0] <= 3
                elif name.endswith((FIXED, ABSENT)):
                    assert sizes == [2]
                assert cell["metrics"]["removed"] == sum(sizes) / len(sizes)
            assert row["methods"][PLANTED_CONTAMINATION]["metrics"]["f1"] == 1.0


def test_a_clean_window_has_nothing_to_remove(result):
    (row,) = result[1]["per_window"]["0"]
    none, planted = row["methods"][NONE], row["methods"][PLANTED_CONTAMINATION]
    assert planted["units"] == [[]]
    assert planted["metrics"] == none["metrics"]
    assert none["metrics"]["f1"] == 1.0
    assert row["methods"][variant(GAUSS_NEWTON, FIXED)]["metrics"]["f1"] == 0.0


def test_each_ranking_has_its_own_selected_rule(result):
    selection = result[1]["selection"]
    assert set(selection) == set(RANKINGS)
    for record in selection.values():
        assert set(record["mean_f1"]) == {"outlier@4", "outlier@2", "gap"}
        assert record["mean_f1"][record["rule"]] == max(record["mean_f1"].values())


def test_comparisons_are_paired_differences(result):
    metrics = result[1]
    a, b = variant(GAUSS_NEWTON, FIXED), variant(SELF_ANOMALY, FIXED)
    rows = [r["methods"] for r in metrics["per_window"]["0.1"]]
    for field in FIELDS:
        got = metrics["summary"]["0.1"]["comparisons"][f"{a} - {b}"][field]
        assert got["pairs"] == 2
        assert got["mean_difference"] == pytest.approx(
            np.mean([r[a]["metrics"][field] - r[b]["metrics"][field] for r in rows])
        )
    assert f"{variant(GAUSS_NEWTON, ABSENT)} - {NONE}" not in metrics["summary"]["0"]["comparisons"]


def test_primary_tests_are_holm_adjusted():
    fields = {"x": {"p_value": 0.01}, "y": {"p_value": 0.04}, "z": {"p_value": 0.001}}
    summary = {"0.05": {"comparisons": {"a - b": fields}}}
    got = primary_tests(summary, {"rate": 0.05, "methods": ["a", "b"], "metrics": ["y", "x"]})
    assert got == {"y": {"p_value": 0.04, "holm_p_value": 0.04}, "x": {"p_value": 0.01, "holm_p_value": 0.02}}


def test_detection_table_matches_the_metrics(result):
    out, metrics = result
    with (out / "detection.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 * len(ALWAYS) + 1
    for row in rows:
        cell = metrics["summary"][row["rate"]]["methods"][row["method"]]
        for field in DETECTION_FIELDS:
            assert float(row[f"{field}_mean"]) == pytest.approx(cell[field]["mean"], abs=1e-6)


def test_development_seeds_cannot_be_confirmation_seeds(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(CONFIG.format(root=tmp_path, development=2), encoding="utf-8")
    with pytest.raises(ValueError, match="both development and confirmation"):
        run(path)
