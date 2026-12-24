"""Tests for the event-explanation experiment on a tiny configuration."""

from __future__ import annotations

import json
import math

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.event_explanations import (  # noqa: E402
    METHODS,
    ORACLE,
    compare,
    json_ready,
    mean_rows,
    nan_mean,
    run,
    spread,
)

CONFIG = """seeds = [0, 1]
classifier_seeds = [0, 1]
output_root = "{root}"
slug = "t"
[explanations]
sizes = [1, 3]
overlap_size = 3
shapley_orders = 2
integration_steps = 4
random_draws = 2
masks = {{ epochs = 3 }}
[primary]
setting = "tagged"
metric = "average_precision"
comparisons = [["integrated_gradients", "token_rarity"]]
[base]
train_sessions = 20
test_sessions = 8
test_attacks = 2
[detector]
embedding = {{ vector_size = 8, epochs = 1 }}
classifier = {{ hidden = 8, epochs = 5 }}
[settings.tagged]
"""


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    root = tmp_path_factory.mktemp("explanations")
    config = root / "c.toml"
    config.write_text(CONFIG.format(root=root))
    return run(config)


def test_undefined_values_are_skipped():
    assert nan_mean([1.0, math.nan, 3.0]) == 2.0 and math.isnan(nan_mean([math.nan]))
    assert mean_rows([{"a": 1.0}, {"a": math.nan}]) == {"a": 1.0}
    assert spread([1.0, 3.0, math.nan]) == {"mean": 2.0, "std": pytest.approx(math.sqrt(2)), "n": 2}
    assert spread([math.nan]) == {"mean": None, "std": None, "n": 0}
    assert json_ready({"a": [math.nan, 1.0]}) == {"a": [None, 1.0]}


def test_compare_adjusts_over_the_declared_pairs():
    seeds = [{"methods": {"x": {"m": v}, "y": {"m": 0.0}, "z": {"m": v}}} for v in (1.0, 2.0, 3.0)]
    result = compare(seeds, [["x", "y"], ["x", "z"]], "m")
    assert result["x - y"]["p_value"] == 0.25 and result["x - y"]["holm_p_value"] == 0.5
    assert result["x - z"]["holm_p_value"] == 1.0


def test_every_method_is_recorded(output):
    metrics = json.loads((output / "metrics.json").read_text())
    summary = metrics["settings"]["tagged"]["summary"]
    assert set(summary["methods"]) == {*METHODS, ORACLE}
    for row in summary["methods"].values():
        assert {"average_precision", "necessity@1", "sufficiency_gap@3", "top_event_overlap"} <= set(row)
    assert summary["methods"][ORACLE]["average_precision"]["mean"] == 1.0
    assert set(metrics["primary"]["results"]) == {"integrated_gradients - token_rarity"}


def test_symmetric_messages_cover_every_own_step(output):
    coverage = json.loads((output / "metrics.json").read_text())["settings"]["tagged"]["summary"]["coverage"]
    assert coverage["symmetric"]["fraction"]["mean"] == 1.0
    assert coverage["directed"]["fraction"]["mean"] < 0.5


def test_table_has_one_line_per_defined_value(output):
    lines = (output / "summary.csv").read_text().splitlines()
    assert lines[0] == "setting,method,metric,mean,std,n"
    assert any(line.startswith("tagged,shapley,necessity@1,") for line in lines)
