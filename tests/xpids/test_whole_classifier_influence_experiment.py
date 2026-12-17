"""Tests for the whole-classifier influence experiment."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.whole_classifier_influence import REFERENCE, estimate_name, run  # noqa: E402
from xpids.attribution.whole_classifier import Curvature  # noqa: E402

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
checkpoint_every = 2
top_k = 3
[detector]
name = "convex"
kind = "flash"
embedding = {{ vector_size = 6, epochs = 1 }}
classifier = {{ hidden = 4, epochs = 4, normalize_output = false, double_softmax = false }}
"""

ESTIMATES = {
    "whole_hessian@0",
    "whole_hessian@0.01",
    "whole_gauss_newton@0",
    "whole_gauss_newton@0.01",
    "whole_hessian_plain@0",
    "whole_gauss_newton_plain@0",
    "final_layer_influence@0",
    "tracin_cp",
    "tracin_adam",
    "grad_dot_final",
}


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    root = tmp_path_factory.mktemp("whole_classifier")
    config = root / "c.toml"
    config.write_text(CONFIG.format(root=root))
    return run(config)


@pytest.fixture(scope="module")
def metrics(output):
    return json.loads((output / "metrics.json").read_text())


def test_estimate_names():
    assert estimate_name(Curvature.HESSIAN, 0.001, True) == "whole_hessian@0.001"
    assert estimate_name(Curvature.GAUSS_NEWTON, 0.0, False) == "whole_gauss_newton_plain@0"


def test_writes_every_record(output):
    for name in ("config.toml", "metrics.json", "env.json", "agreement.csv", "quality.csv"):
        assert (output / name).exists(), name
    env = json.loads((output / "env.json").read_text())
    assert len(env["experiment_script_sha256"]) == 64


def test_every_seed_records_estimates_diagnostics_and_cost(metrics):
    assert [r["seed"] for r in metrics["per_seed"]] == [0, 1]
    for row in metrics["per_seed"]:
        assert set(row["curvature"]) == {"hessian", "gauss_newton"}
        assert row["curvature"]["gauss_newton"]["negative_eigenvalues"] == 0
        assert abs(row["first_layer_scale"]["cosine"]) < 1e-8
        assert row["first_layer_scale"]["stationarity_gap"] >= 1.0
        part = row["kinds"]["process_tree"]
        assert set(part["agreement"]) == ESTIMATES
        assert set(part["seconds_per_unit"]) == ESTIMATES | {REFERENCE}
        assert {"suspect", "contaminated", "poisoned"} == set(part["quality"])
        assert set(part["quality"]["contaminated"]) == ESTIMATES | {REFERENCE, "random"}


def test_summary_and_tables_cover_every_estimate(output, metrics):
    summary = metrics["summary"]["kinds"]["process_tree"]
    assert set(summary["agreement"]) == ESTIMATES
    assert summary["agreement"]["tracin_adam"]["pearson"]["n"] == 2
    rows = (output / "agreement.csv").read_text().strip().splitlines()
    assert len(rows) == 1 + len(ESTIMATES)
    assert all(line.split(",")[2] == REFERENCE for line in rows[1:])
    assert metrics["note"] == "synthetic benchmark; no real data"
