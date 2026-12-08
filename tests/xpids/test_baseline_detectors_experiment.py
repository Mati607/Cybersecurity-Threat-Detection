"""Tests for the baseline-detector experiment."""

from __future__ import annotations

import csv
import json
import math

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.baseline_detectors import run, summarise  # noqa: E402


def test_summarise_by_hand_ignores_nan():
    rows = [{"a": 1.0}, {"a": 3.0}, {"a": math.nan}]
    assert summarise(rows, ["a"])["a"] == {"mean": 2.0, "std": math.sqrt(2.0), "min": 1.0, "max": 3.0, "n": 2}


def test_run_writes_metrics_and_table(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text(
        f'seeds = [0, 1]\noutput_root = "{tmp_path}"\nslug = "t"\n'
        'detectors = ["vocabulary", "naive_bayes_type"]\n'
        "[evaluation]\nfolds = 3\nquantile = 0.9\n"
        "[base]\ntrain_sessions = 20\ntest_sessions = 10\ntest_attacks = 2\n"
        '[settings.tagged]\n[settings.full]\ncamouflage = "full"\n'
    )
    out = run(config)
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics["settings"]) == {"tagged", "full"}
    tagged = metrics["settings"]["tagged"]
    assert len(tagged["per_seed"]) == 2
    assert set(tagged["summary"]) == {"vocabulary", "naive_bayes_type"}
    assert tagged["summary"]["vocabulary"]["chain_detection_rate"]["n"] == 2
    with (out / "summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["setting"], r["detector"]) for r in rows] == [
        ("tagged", "vocabulary"), ("tagged", "naive_bayes_type"),
        ("full", "vocabulary"), ("full", "naive_bayes_type"),
    ]


def test_run_rejects_unknown_detectors(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text(
        f'seeds = [0]\noutput_root = "{tmp_path}"\nslug = "t"\ndetectors = ["magic"]\n'
        "[evaluation]\nfolds = 2\nquantile = 0.9\n[base]\n[settings.a]\n"
    )
    with pytest.raises(ValueError, match="magic"):
        run(config)
