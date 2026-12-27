"""Tests for the routed-detector experiment on hand-made values and a tiny configuration."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.routed_detector import Condition, run, run_tests, select_condition  # noqa: E402

CONFIG = """seeds = [0, 1]
classifier_seeds = [0, 1]
output_root = "{root}"
slug = "t"
neighbours = 3
folds = 2
quantile = 0.9
[base]
train_sessions = 30
test_sessions = 12
test_attacks = 4
[settings.clean]
[settings.contaminated]
contamination_rate = 0.1
[detector]
embedding = {{ vector_size = 8, epochs = 1 }}
classifier = {{ hidden = 8, epochs = 5 }}
[conditions.flash]
raw = "flash"
[conditions.rarity]
raw = "rarity"
[conditions.routed]
root = ["distance"]
forked = ["flash"]
[conditions.stratified]
root = ["rarity"]
forked = ["rarity"]
[primary.gain]
setting = "clean"
first = "routed.quality.within_root"
second = "flash.quality.within_root"
[selection]
setting = "clean"
field = "quality.average_precision"
candidates = ["routed", "stratified"]
"""


def test_condition_tables_are_raw_or_routed_but_not_both():
    assert Condition.from_table("a", {"raw": "flash"}).raw == "flash"
    assert Condition.from_table("b", {"root": ["rarity"], "forked": ["flash"]}).forked == ("flash",)
    for table in ({}, {"root": ["rarity"]}, {"raw": "flash", "root": ["rarity"], "forked": ["flash"]}):
        with pytest.raises(ValueError, match="either raw"):
            Condition.from_table("c", table)


def test_tests_read_their_own_setting_and_are_adjusted_together():
    def seed(first: float) -> dict:
        return {"conditions": {"x": {"q": {"v": first}}, "y": {"q": {"v": 0.5}}}}

    settings = {"clean": [seed(0.6), seed(0.7), seed(0.8)], "dirty": [seed(0.4), seed(0.3), seed(0.2)]}
    tests = {s: {"setting": s, "first": "x.q.v", "second": "y.q.v"} for s in settings}
    results = run_tests(settings, tests)
    assert results["clean"]["mean_difference"] == pytest.approx(0.2)
    assert results["dirty"]["mean_difference"] == pytest.approx(-0.2)
    assert results["clean"]["p_value"] == 0.25 and results["clean"]["holm_p_value"] == 0.5


def test_selection_ignores_conditions_that_are_not_candidates():
    summary = {"clean": {c: {"q": {"v": {"mean": m}}} for c, m in (("raw", 0.9), ("a", 0.4), ("b", 0.6))}}
    rule = {"setting": "clean", "field": "q.v", "candidates": ["a", "b"]}
    assert select_condition(summary, rule)["selected"] == "b"


def test_run_records_every_setting_and_condition(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text(CONFIG.format(root=tmp_path))
    out = run(config)
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics["summary"]) == {"clean", "contaminated"}
    clean = metrics["per_seed"]["clean"][0]["conditions"]
    assert set(clean) == {"flash", "rarity", "routed", "stratified"}
    # Scaling a stratum keeps its order, so ranking within it is unchanged up to ties below the tail.
    assert clean["routed"]["quality"]["within_forked"] == pytest.approx(clean["flash"]["quality"]["within_forked"], abs=0.1)
    assert 0 <= clean["routed"]["detection"]["false_alarm_rate_root"] <= 1
    assert metrics["primary"]["gain"]["pairs"] == 2
    assert metrics["selection"]["selected"] in {"routed", "stratified"}
    assert (out / "summary.csv").read_text().startswith("setting,condition,part,field")
