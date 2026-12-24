"""Tests for the creation-event experiment on a tiny configuration."""

from __future__ import annotations

import json
import math

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.creation_event import difference, run  # noqa: E402

CONFIG = """seeds = [0, 1]
classifier_seeds = [0]
output_root = "{root}"
slug = "t"
floor_tolerance = 0.001
primary_setting = "tagged"
[base]
train_sessions = 20
test_sessions = 10
test_attacks = 4
[detector]
embedding = {{ vector_size = 8, epochs = 1 }}
classifier = {{ hidden = 8, epochs = 5 }}
[settings.tagged]
"""


def test_difference_skips_seeds_without_both_values():
    rows = [{"a": 2.0, "b": 1.0}, {"a": math.nan, "b": 1.0}, {"a": 4.0, "b": 1.0}]
    result = difference(rows, lambda r: r["a"], lambda r: r["b"])
    assert result["pairs"] == 2 and result["mean_difference"] == 2.0


def test_run_records_effects_strata_and_ablations(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text(CONFIG.format(root=tmp_path))
    metrics = json.loads((run(config) / "metrics.json").read_text())
    setting = metrics["settings"]["tagged"]
    # Four chains of the four templates hold ten processes; only their four entry processes are roots.
    assert setting["summary"]["counts"]["malicious_forked"]["mean"] == 6
    assert setting["summary"]["counts"]["malicious_root"]["mean"] == 4
    assert set(setting["summary"]["detection"]) == {"none", "to_processes", "all"}
    assert setting["summary"]["effects"]["malicious"]["other_step_count"]["mean"] > 0
    assert set(metrics["primary"]["results"]) == {"creation_vs_other_steps", "within_forked_vs_within_root"}
    for row in setting["summary"]["detection"].values():
        assert set(row["at_floor"]) == {"malicious_forked", "malicious_root", "benign_forked", "benign_root"}
