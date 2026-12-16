"""Tests for the stationary final layer and exact final-layer reference experiment."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.final_layer_reference import POINTS, REFERENCES, run  # noqa: E402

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
unit_kinds = ["process_tree"]
dampings = [0.0, 0.01]
frozen_seed_offsets = [0, 7]
top_k = 3
[attribution.newton]
max_iterations = 10
[detectors.normalised]
kind = "flash"
embedding = {{ vector_size = 8, epochs = 1 }}
classifier = {{ hidden = 8, epochs = 4 }}
[detectors.convex]
kind = "flash"
embedding = {{ vector_size = 8, epochs = 1 }}
classifier = {{ hidden = 8, epochs = 4, normalize_output = false, double_softmax = false }}
"""

ESTIMATES = {
    f"{point}:{name}"
    for point in POINTS
    for name in ("influence@0", "influence@0.01", "influence_newton@0", "influence_newton@0.01", "representer")
}


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    root = tmp_path_factory.mktemp("final_layer")
    config = root / "c.toml"
    config.write_text(CONFIG.format(root=root))
    return run(config)


@pytest.fixture(scope="module")
def metrics(output):
    return json.loads((output / "metrics.json").read_text())


def test_records_both_final_layers_for_every_seed(metrics):
    assert [r["seed"] for r in metrics["per_seed"]] == [0, 1]
    assert "synthetic" in metrics["note"]
    for row in metrics["per_seed"]:
        normalised, convex = row["normalised"], row["convex"]
        assert abs(normalised["scale"]["trained"]["cosine"]) < 1e-9
        assert normalised["scale"]["trained"]["stationarity_gap"] >= 1.0
        assert set(normalised["detection"]) == {"trained", "descended"}
        assert convex["stationary_trace"]["converged"] is True
        assert convex["scale"]["stationary"]["stationarity_gap"] < 1e-6
        assert set(convex["detection"]) == set(POINTS)


def test_convex_kind_compares_every_estimate_with_both_references(metrics):
    kind = metrics["per_seed"][0]["convex"]["kinds"]["process_tree"]
    assert set(kind["agreement"]) == ESTIMATES | {"final_layer_exact"}
    assert set(kind["agreement"]["stationary:influence@0"]) == set(REFERENCES)
    assert set(kind["agreement"]["final_layer_exact"]) == {"lgo_frozen_avg"}
    assert kind["exact_reference"]["converged_fraction"] == 1.0
    assert kind["diagnostics"]["stationary"]["shift"] == 0.0
    assert set(kind["quality"]["contaminated"]) == ESTIMATES | set(REFERENCES) | {"random"}
    assert kind["units"] > 0 and kind["targets"] > 0


def test_summary_and_tables(output, metrics):
    summary = metrics["summary"]
    assert summary["convex"]["stationary_trace"]["converged"]["mean"] == 1.0
    assert summary["normalised"]["descent"]["converged"]["n"] == 2
    agreement = (output / "agreement.csv").read_text().splitlines()
    assert agreement[0].startswith("unit_kind,estimate,reference,pearson_mean")
    assert len(agreement) == 1 + len(ESTIMATES) * 2 + 1
    quality = (output / "quality.csv").read_text().splitlines()
    assert len(quality) == 1 + 3 * (len(ESTIMATES) + 3)
    assert {"config.toml", "env.json", "metrics.json"} <= {p.name for p in output.iterdir()}
