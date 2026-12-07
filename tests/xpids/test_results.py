"""Tests for result recording."""

from __future__ import annotations

import json

from xpids.results import RunRecorder, package_versions, peak_rss_bytes


def test_recorder_writes_config_metrics_and_env(tmp_path):
    recorder = RunRecorder(tmp_path, "demo", date="2026-01-02")
    out = recorder.write("seed = 1\n", {"f1": 0.5}, {"note": "x"})
    assert out == tmp_path / "2026-01-02-demo"
    assert (out / "config.toml").read_text() == "seed = 1\n"
    assert json.loads((out / "metrics.json").read_text()) == {"f1": 0.5}
    env = json.loads((out / "env.json").read_text())
    assert env["device"] == "cpu" and env["note"] == "x"
    assert env["wall_seconds"] >= 0 and env["peak_rss_bytes"] > 0
    assert "git_sha" in env and "python" in env


def test_package_versions_skips_missing_packages():
    assert package_versions(["definitely-not-installed-xyz"]) == {}


def test_peak_rss_is_positive():
    assert peak_rss_bytes() > 0
