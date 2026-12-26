"""Tests for the root-process experiment on hand-made values and a tiny configuration."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.root_processes import RARITY, run, run_tests, select_condition, value  # noqa: E402

CONFIG = """seeds = [0, 1]
classifier_seeds = [0, 1]
output_root = "{root}"
slug = "t"
reference = "directed"
[base]
train_sessions = 20
test_sessions = 10
test_attacks = 4
[detector]
embedding = {{ vector_size = 8, epochs = 1 }}
classifier = {{ hidden = 8, epochs = 5 }}
[outputs.notebook]
[outputs.convex]
normalize_output = false
double_softmax = false
[conditions.directed]
[conditions.imputed_parent]
imputed_parent = true
[conditions.dropped]
message_dropout = 0.5
[calibration]
conditions = ["dropped"]
folds = 2
quantile = 0.9
[primary.gain]
output = "convex"
first = "dropped.quality.within_root"
second = "directed.quality.within_root"
[selection]
output = "convex"
field = "quality.within_root"
candidates = ["imputed_parent", "dropped"]
"""


def seed_result(directed: float, dropped: float, rarity: float) -> dict:
    conditions = {n: {"quality": {"overall": v}} for n, v in (("directed", directed), ("dropped", dropped))}
    return {"outputs": {"convex": conditions}, RARITY: {"quality": {"overall": rarity}}}


def test_value_reads_conditions_and_the_model_free_reference():
    result = seed_result(0.5, 0.7, 0.9)
    assert value(result, "convex", "dropped.quality.overall") == 0.7
    assert value(result, "convex", "token_rarity.quality.overall") == 0.9


def test_run_tests_adjusts_over_the_family():
    rows = [seed_result(0.5, 0.5 + d, 0.4) for d in (0.1, 0.2, 0.3)]
    tests = {
        "gain": {"output": "convex", "first": "dropped.quality.overall", "second": "directed.quality.overall"},
        "same": {"output": "convex", "first": "directed.quality.overall", "second": "directed.quality.overall"},
    }
    results = run_tests(rows, tests)
    assert results["gain"]["mean_difference"] == pytest.approx(0.2)
    assert results["gain"]["p_value"] == 0.25 and results["gain"]["holm_p_value"] == 0.5
    assert results["same"]["p_value"] == 1.0


def test_selection_takes_the_best_candidate_only():
    parts = {c: {"quality": {"overall": {"mean": m}}} for c, m in (("directed", 0.9), ("a", 0.4), ("b", 0.6))}
    rule = {"output": "convex", "field": "quality.overall", "candidates": ["a", "b"]}
    chosen = select_condition({"outputs": {"convex": parts}}, rule)
    assert chosen["selected"] == "b" and chosen["means"] == {"a": 0.4, "b": 0.6}


def test_run_records_every_condition_and_calibrates_only_the_listed_ones(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text(CONFIG.format(root=tmp_path))
    out = run(config)
    metrics = json.loads((out / "metrics.json").read_text())
    outputs = metrics["summary"]["outputs"]
    assert set(outputs) == {"notebook", "convex"}
    assert set(outputs["convex"]) == {"directed", "imputed_parent", "dropped"}
    assert "detection" not in outputs["convex"]["directed"]
    assert 0 <= outputs["convex"]["dropped"]["detection"]["chain_detection_rate"]["mean"] <= 1
    assert set(metrics["secondary_against_reference"]["convex"]) == {"imputed_parent", "dropped"}
    assert metrics["primary"]["gain"]["pairs"] == 2
    assert metrics["selection"]["selected"] in {"imputed_parent", "dropped"}
    seed = metrics["per_seed"][0]["outputs"]["convex"]
    assert seed["directed"]["quality"] != seed["dropped"]["quality"] or seed["directed"] != seed["dropped"]
    assert (out / "summary.csv").read_text().startswith("output,condition,part,field")
