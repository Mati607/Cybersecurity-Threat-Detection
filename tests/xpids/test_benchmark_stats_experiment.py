"""Tests for the benchmark characterisation experiment."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")

from experiments.benchmark_stats import SeedResult, run, summarise  # noqa: E402


def fake(seed: int, nodes: float) -> SeedResult:
    return SeedResult(seed, "f", True, True, 0.5, {"test": {"nodes": nodes}})


def test_summarise_mean_std_min_max_by_hand():
    summary = summarise([fake(0, 2.0), fake(1, 4.0), fake(2, 6.0)])
    assert summary["test.nodes"] == {"mean": 4.0, "std": 2.0, "min": 2.0, "max": 6.0}
    assert summary["generation_seconds"]["std"] == 0.0


def test_run_writes_results_for_every_setting(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text(
        f'seeds = [0, 1]\noutput_root = "{tmp_path}"\nslug = "t"\n'
        "[base]\ntrain_sessions = 8\ntest_sessions = 4\ntest_attacks = 1\n"
        "[settings.clean]\n[settings.dirty]\ncontamination_rate = 0.2\n"
    )
    out = run(config)
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics["settings"]) == {"clean", "dirty"}
    for setting in metrics["settings"].values():
        assert setting["all_reproducible"] and setting["all_cdm_round_trips"]
        assert len(setting["per_seed"]) == 2
    assert metrics["settings"]["dirty"]["summary"]["corruption.contamination_fraction"]["min"] >= 0.18
    env = json.loads((out / "env.json").read_text())
    assert len(env["experiment_script_sha256"]) == 64
